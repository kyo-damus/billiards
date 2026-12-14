"""Fresh-seed paired evaluation of the Phase35 physical-root-foul guard.

Two strictly defined development comparisons:
- guard_only: C-prime State V + geometry placement on both sides; the ONLY
  difference is root_foul_guard False (base) versus True (final).
- recovery_vs_C: Phase31 C with legacy placement/no guard (base) versus
  C-prime with geometry placement/root guard (final). This tests the
  combined intervention's ability to recover match strength, NOT the
  guard's isolated causal effect.
- value_only_guarded: C (base) versus C-prime (final), BOTH using
  geometry placement and the Phase35 root-foul guard. Only State V differs.

Frozen Micro, Macro Policy, training layout split, WPA rules, MCTS budget.
All input checkpoints and evaluation configurations are SHA-256 audited.
Prior experiment outputs are never overwritten.
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

from scripts.comparisons.eval_nine_ball_macro_ablation import _variant_models
from scripts.comparisons.eval_nine_ball_baselines import _check_seed_isolation
from scripts.eval_nine_ball_hierarchical_v3 import _checkpoint_info, _play_pairs
from scripts.iterate_nine_ball_hierarchical_v3 import _git_commit
from src.game.nine_ball_mcts_agent import NineBallMCTSAgent
from src.game.nine_ball_rack_split import load_rack_layout_split
from src.pipelines.experiment_io import lock_run, write_experiment_json

CPRIME_SHA256 = "3743d650f09644ab7603133fdafbae7c733ec16da986c2b19b07f9f9fd7a9533"
COMPARISONS = ("guard_only", "recovery_vs_C", "value_only_guarded", "kick_recovery_only", "position_witness_only", "break_recovery_only")


def _reference_choice(report):
    """Reproduce the default unguarded root decision from the recorded search."""
    edges = [
        i for i, reason in enumerate(report["root_invalid_reasons"])
        if reason is None
    ]
    if not edges:
        return None
    return max(
        edges, key=lambda i: (
            report["root_visits"][i],
            report["root_empirical_q"][i],
            report["root_priors"][i],
        ),
    )


def _shot_outcomes(output_dir):
    """Observed outcomes with denominators, plus auditable guard decisions."""
    stats = {
        side: Counter(
            shots=0, fouls=0, cue_scratches=0, wrong_ball_first=0,
            legal_target_pots=0, ball_in_hand_shots=0, root_guard_active=0,
            root_guard_fallback=0, root_guard_changed_decision=0,
            root_guard_prevented_immediate_foul=0, root_unknown_foul=0,
            missing_root_reports=0, kick_recovery_attempted=0,
            kick_recovery_selected=0, kick_recovery_selected_foul=0,
            kick_recovery_probes=0, kick_recovery_legal_verified=0,
            kick_recovery_extra_simulations=0, kick_recovery_search_failed=0,
            kick_recovery_selected_verified_live=0,
            position_selected=0, position_exact_pot=0, position_success=0,
            position_witness_selected=0, position_witness_failed=0,
            position_witness_selected_foul=0, position_witness_verified_live=0,
            break_shots=0, break_fouls=0, break_three_ball_short=0,
            break_legal_with_pot=0, break_legal_without_pot=0,
            break_recovery_attempted=0, break_recovery_selected=0,
            break_recovery_probes=0, break_recovery_invalid=0,
            break_recovery_legal_candidates=0, break_recovery_verified_live=0,
            break_recovery_selected_foul=0, break_recovery_selected_short=0,
        )
        for side in ("base", "final")
    }
    for path in sorted(output_dir.glob("seed_*_break_*.json")):
        game = json.loads(path.read_text(encoding="utf-8"))
        players = game["player_models"]
        for row in game.get("trajectory", []):
            if "physical" not in row:
                continue
            label = players[row["player"]]
            x = stats[label]
            x["shots"] += 1
            outcome = row["rule_result"]
            reasons = outcome.get("foul_reasons", [])
            if row.get("state", {}).get("break_shot", False):
                x["break_shots"] += 1
                if outcome["foul"]:
                    x["break_fouls"] += 1
                elif outcome.get("illegal_break", False):
                    x["break_three_ball_short"] += 1
                elif outcome.get("newly_pocketed"):
                    x["break_legal_with_pot"] += 1
                else:
                    x["break_legal_without_pot"] += 1
            if outcome["foul"]:
                x["fouls"] += 1
            if "cue_scratch" in reasons:
                x["cue_scratches"] += 1
            if "wrong_ball_first" in reasons:
                x["wrong_ball_first"] += 1
            if not outcome["foul"] and row["chosen_action"]["target_ball"] in outcome.get("newly_pocketed", []):
                x["legal_target_pots"] += 1
            if row.get("cue_placement") is not None:
                x["ball_in_hand_shots"] += 1
            search = row["chosen_action"].get("macro_search")
            if not isinstance(search, dict) or "root_foul_guard" not in search:
                x["missing_root_reports"] += 1
                continue
            if search.get("root_foul_guard_applied", False):
                x["root_guard_active"] += 1
            if search.get("root_foul_guard_fallback", False):
                x["root_guard_fallback"] += 1
            recovery = search.get("kick_recovery") or {}
            x["kick_recovery_attempted"] += int(recovery.get("attempted", False))
            x["kick_recovery_selected"] += int(recovery.get("selected", False))
            x["kick_recovery_search_failed"] += int(bool(recovery.get("error")))
            if recovery.get("selected", False):
                events = row["physical"].get("events", [])
                hits = [e["time_s"] for e in events if e["kind"] == "BALL_COLLISION"
                        and (e["ball1"] == 0 or e["ball2"] == 0)]
                verified = bool(hits and any(
                    e["kind"] == "RAIL_COLLISION" and e["ball1"] == 0
                    and e["time_s"] < min(hits) for e in events
                ))
                x["kick_recovery_selected_verified_live"] += int(verified and not outcome["foul"])
            x["kick_recovery_selected_foul"] += int(
                recovery.get("selected", False) and outcome["foul"]
            )
            x["kick_recovery_probes"] += recovery.get("probes", 0)
            x["kick_recovery_legal_verified"] += recovery.get("legal_verified", 0)
            x["kick_recovery_extra_simulations"] += recovery.get("extra_simulations", 0)
            br = search.get("chosen_break_execution") or {}
            x["break_recovery_attempted"] += int(br.get("attempted", False))
            x["break_recovery_selected"] += int(br.get("selected", False))
            x["break_recovery_probes"] += br.get("probes", 0)
            x["break_recovery_invalid"] += br.get("invalid", 0)
            x["break_recovery_legal_candidates"] += br.get("legal_candidates", 0)
            if br.get("selected", False):
                foul = outcome["foul"]
                short = outcome.get("illegal_break", False)
                x["break_recovery_selected_foul"] += int(foul)
                x["break_recovery_selected_short"] += int(short)
                x["break_recovery_verified_live"] += int(not foul and not short)
            position = search.get("chosen_position_execution")
            if position is not None:
                x["position_selected"] += 1
                # Decode the logged region, not a predicted success flag.
                from src.common.table import TABLE_WIDTH, TABLE_LENGTH
                import math
                action = row["chosen_action"]
                g = action["goal_v3"]
                before, after = row["state"], row["next_state"]
                target = action["target_ball"]
                numbers = before["ball_numbers"]
                idx = numbers.index(target)
                next_ball = min((n for n, pocket in zip(numbers, before["pocket_indices"])
                                 if n != 0 and n != target and pocket < 0), default=None)
                exact = (not outcome["foul"] and
                         after["pocket_indices"][idx] == action["target_pocket"])
                continues = (exact and not outcome["turn_changed"]
                             and outcome["rack_winner"] is None and next_ball is not None
                             and after["pocket_indices"][numbers.index(next_ball)] < 0)
                stop = (g[26] * TABLE_WIDTH, g[27] * TABLE_LENGTH)
                radius = g[28] * math.hypot(TABLE_WIDTH, TABLE_LENGTH)
                success = bool(continues and math.dist(after["positions"][0], stop) <= radius + 1e-6)
                x["position_exact_pot"] += int(exact)
                x["position_success"] += int(success)
                x["position_witness_failed"] += int(position.get("witness_failed", False))
                if position.get("witness_selected", False):
                    x["position_witness_selected"] += 1
                    x["position_witness_selected_foul"] += int(outcome["foul"])
                    x["position_witness_verified_live"] += int(success)
            chosen = search["chosen_index"]
            fouls = search["root_observed_foul"]
            if fouls[chosen] is None:
                x["root_unknown_foul"] += 1
            if search["root_foul_guard"]:
                unguarded = _reference_choice(search)
                if unguarded is not None and chosen != unguarded:
                    x["root_guard_changed_decision"] += 1
                    if fouls[unguarded] is True and fouls[chosen] is False:
                        x["root_guard_prevented_immediate_foul"] += 1
    return {label: dict(counts) for label, counts in stats.items()}


def _make_configuration(args, training, variants, split_record):
    settings = training["settings"]
    cprime = dict(variants["C"])
    cprime["state_v"] = _checkpoint_info(
        args.cprime_value_checkpoint, expected_sha256=CPRIME_SHA256,
    )
    cmodel = variants["C"]
    if args.comparison == "guard_only":
        models = {"base": cprime, "final": cprime}
        modes = {
            "base": {"cue_placement_mode": "geometry", "root_foul_guard": False},
            "final": {"cue_placement_mode": "geometry", "root_foul_guard": True},
        }
    elif args.comparison == "recovery_vs_C":
        models = {"base": cmodel, "final": cprime}
        modes = {
            "base": {"cue_placement_mode": "legacy", "root_foul_guard": False},
            "final": {"cue_placement_mode": "geometry", "root_foul_guard": True},
        }
    elif args.comparison == "kick_recovery_only":
        # C is the provisional reference. Both sides have the same weights,
        # geometric placement and foul guard; only root kick recovery varies.
        models = {"base": cmodel, "final": cmodel}
        modes = {
            "base": {"cue_placement_mode": "geometry", "root_foul_guard": True, "kick_recovery": False},
            "final": {"cue_placement_mode": "geometry", "root_foul_guard": True, "kick_recovery": True},
        }
    elif args.comparison == "position_witness_only":
        models = {"base": cmodel, "final": cmodel}
        common = {"cue_placement_mode": "geometry", "root_foul_guard": True,
                  "kick_recovery": True}
        modes = {"base": dict(common, position_witness_fallback=False),
                 "final": dict(common, position_witness_fallback=True)}
        if not settings.get("outcome_position", False):
            raise ValueError("Position witness comparison requires outcome_position")
    elif args.comparison == "break_recovery_only":
        models = {"base": cmodel, "final": cmodel}
        common = {"cue_placement_mode": "geometry", "root_foul_guard": True,
                  "kick_recovery": True, "position_witness_fallback": True}
        modes = {"base": dict(common, break_recovery=False),
                 "final": dict(common, break_recovery=True)}
        if not settings.get("outcome_position", False) or not settings.get("learned_break", False):
            raise ValueError("Break recovery comparison requires outcome_position and learned_break")
    elif args.comparison == "value_only_guarded":
        models = {"base": cmodel, "final": cprime}
        modes = {
            "base": {"cue_placement_mode": "geometry", "root_foul_guard": True},
            "final": {"cue_placement_mode": "geometry", "root_foul_guard": True},
        }
    else:
        raise ValueError(f"Unknown comparison: {args.comparison}")
    if models["base"]["micro"] != models["final"]["micro"]:
        raise ValueError("Micro checkpoint differs across comparison sides")
    if models["base"]["policy"] != models["final"]["policy"]:
        raise ValueError("Macro Policy checkpoint differs across comparison sides")
    if args.comparison == "guard_only" and models["base"] != models["final"]:
        raise ValueError("Guard-only comparison must have identical model checkpoints")
    if args.comparison == "value_only_guarded":
        if models["base"]["state_v"]["sha256"] == models["final"]["state_v"]["sha256"]:
            raise ValueError("Value-only comparison requires different State V checkpoints")
        if modes["base"] != modes["final"]:
            raise ValueError("Value-only comparison must use identical agent settings")
    search = {
        "simulations": settings["mcts_simulations"],
        "max_depth": settings["mcts_max_depth"],
        "c_puct": settings["mcts_c_puct"],
        "gamma": settings["gamma"],
        "root_min_visits": settings["mcts_root_min_visits"],
        "learned_safety": settings.get("learned_safety", False),
        "learned_break": settings.get("learned_break", False),
        "outcome_position": settings.get("outcome_position", False),
        "match_aware": True,
        "wpa_break_rules": True,
    }
    config = {
        "evaluation_git_commit": _git_commit(),
        "comparison": ({"break_recovery_only": "phase40_", "position_witness_only": "phase39_", "kick_recovery_only": "phase38_"}.get(args.comparison, "phase35_")) + args.comparison,
        "training_git_commit": training.get("source_git_commit"),
        "training_manifest": str(args.training_manifest),
        "value_cprime_expected_sha256": CPRIME_SHA256,
        "checkpoints": models,
        "agent_modes": modes,
        "race_to": settings["race_to"],
        "break_policy": settings.get("break_policy", "alternate"),
        "pairs": args.pairs,
        "start_seed": args.start_seed,
        "max_shots_per_rack": settings["max_shots_per_rack"],
        "search": search,
        "rack_layout_split": split_record,
        "device": args.device,
    }
    return config


def evaluate(args, *, agent_factory=None, simulator_factory=None):
    if args.comparison not in COMPARISONS:
        raise ValueError(f"comparison must be one of {COMPARISONS}")
    if args.pairs < 1 or args.start_seed < 0:
        raise ValueError("pairs must be positive and seed must be nonnegative")
    if args.device == "cuda":
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not gpu or "," in gpu:
            raise ValueError("Set exactly one CUDA_VISIBLE_DEVICES GPU number")

    training = json.loads(args.training_manifest.read_text(encoding="utf-8"))
    variants = _variant_models(training)
    settings = training["settings"]
    if settings.get("race_to", 1) <= 1 or not settings.get("wpa_break_rules", False):
        raise ValueError("Only completed WPA multi-rack nine-ball evaluation supported")
    _check_seed_isolation(training, args.start_seed, args.pairs)
    split_record = training.get("rack_layout_split")
    if not split_record:
        raise ValueError("A recorded rack layout split is mandatory")
    split = load_rack_layout_split(split_record["path"])
    if split.sha256 != split_record["sha256"]:
        raise ValueError("Rack layout split hash changed")

    config = _make_configuration(args, training, variants, split_record)
    root = args.output_dir
    if args.resume:
        if not root.is_dir():
            raise FileNotFoundError(f"Cannot resume missing directory: {root}")
    elif root.exists():
        raise FileExistsError(f"Refusing to overwrite: {root}")
    else:
        root.mkdir(parents=True, exist_ok=False)

    with lock_run(root):
        config_path = root / "evaluation_config.json"
        if args.resume:
            saved = json.loads(config_path.read_text(encoding="utf-8"))
            expected = dict(config, evaluation_git_commit=saved["evaluation_git_commit"])
            if saved != expected:
                raise ValueError("Cannot resume: checkpoint/seed/setting/mode mismatch")
        else:
            write_experiment_json(config_path, config)

        summary_path = root / "summary.json"
        if summary_path.exists():
            result = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            if agent_factory is None:
                agent_factory = NineBallMCTSAgent
            if simulator_factory is None:
                from src.env.multi_ball_fastfiz import MultiBallFastFizSimulator
                simulator_factory = MultiBallFastFizSimulator
            agents = {
                label: agent_factory(
                    model["micro"]["path"],
                    macro_policy_checkpoint=model["policy"]["path"],
                    state_value_checkpoint=model["state_v"]["path"],
                    cue_placement_mode=config["agent_modes"][label]["cue_placement_mode"],
                    root_foul_guard=config["agent_modes"][label]["root_foul_guard"],
                    kick_recovery=config["agent_modes"][label].get("kick_recovery", False),
                    **({"position_witness_fallback": config["agent_modes"][label]["position_witness_fallback"]}
                       if "position_witness_fallback" in config["agent_modes"][label] else {}),
                    **({"break_recovery": config["agent_modes"][label]["break_recovery"]}
                       if "break_recovery" in config["agent_modes"][label] else {}),
                    device=args.device,
                    layout_split=split,
                    **config["search"],
                )
                for label, model in config["checkpoints"].items()
            }
            stride = 2 * settings["race_to"]
            seeds = range(args.start_seed, args.start_seed + args.pairs * stride, stride)
            result = _play_pairs(root, config, seeds, agents, simulator_factory, split)
            result["physical_shot_outcomes"] = _shot_outcomes(root)
            write_experiment_json(summary_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training-manifest", type=Path, required=True)
    p.add_argument("--cprime-value-checkpoint", type=Path, required=True)
    p.add_argument("--comparison", choices=COMPARISONS, default="guard_only")
    p.add_argument("--pairs", type=int, default=1)
    p.add_argument("--start-seed", type=int, default=1730000)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    evaluate(parse_args())
