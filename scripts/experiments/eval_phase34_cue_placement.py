"""Paired C (or C-prime) ball-in-hand placement ablation.

Both sides have IDENTICAL frozen Micro, Macro Policy, State V, match rules
and MCTS settings. Only the ordering of cue-ball placement candidates
changes: legacy distance-first versus unobstructed-pocket geometry.

This is a developmental comparison. It does not measure a new trained model.
"""
import argparse
import json
import os
from pathlib import Path

from scripts.comparisons.eval_nine_ball_macro_ablation import _variant_models
from scripts.comparisons.eval_nine_ball_baselines import _check_seed_isolation
from scripts.eval_nine_ball_hierarchical_v3 import _checkpoint_info, _play_pairs
from scripts.iterate_nine_ball_hierarchical_v3 import _git_commit
from src.game.nine_ball_mcts_agent import NineBallMCTSAgent
from src.game.nine_ball_rack_split import load_rack_layout_split
from src.pipelines.experiment_io import lock_run, write_experiment_json


def _ball_in_hand_outcomes(output_dir):
    """Count *actual* first shots after ball-in-hand, never inferred wins."""
    stats = {
        label: {"shots": 0, "fouls": 0, "legal_target_pots": 0,
                "turn_or_rack_retained": 0}
        for label in ("base", "final")
    }
    for path in sorted(output_dir.glob("seed_*_break_*.json")):
        game = json.loads(path.read_text(encoding="utf-8"))
        players = game["player_models"]
        for shot in game.get("trajectory", []):
            if shot.get("cue_placement") is None or "physical" not in shot:
                continue
            label = players[shot["player"]]
            current = stats[label]
            current["shots"] += 1
            result = shot["rule_result"]
            if result["foul"]:
                current["fouls"] += 1
            else:
                target = shot["chosen_action"]["target_ball"]
                if target in result.get("newly_pocketed", []):
                    current["legal_target_pots"] += 1
                if not result["turn_changed"]:
                    current["turn_or_rack_retained"] += 1
    return stats


def evaluate(args, *, agent_factory=None, simulator_factory=None):
    if args.pairs < 1 or args.start_seed < 0:
        raise ValueError("pairs must be positive and start-seed nonnegative")
    if args.device == "cuda":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not visible or "," in visible:
            raise ValueError("Set exactly one CUDA_VISIBLE_DEVICES GPU ID")
    training = json.loads(args.training_manifest.read_text(encoding="utf-8"))
    if (
        training.get("kind") != "nine_ball_macro_micro_alternating_v3"
        or training.get("status") != "completed"
        or training.get("cross_revision_resume")
        or not training.get("rounds")
    ):
        raise ValueError("A completed, single-revision Phase29 training manifest is required")
    settings = training["settings"]
    if settings.get("race_to", 1) <= 1 or not settings.get("wpa_break_rules", False):
        raise ValueError("Requires WPA-style multi-rack nine-ball")
    _check_seed_isolation(training, args.start_seed, args.pairs)

    split_record = training.get("rack_layout_split")
    if not split_record:
        raise ValueError("Recorded rack-layout split is required")
    layout_split = load_rack_layout_split(split_record["path"])
    if layout_split.sha256 != split_record["sha256"]:
        raise ValueError("Rack-layout split differs from training manifest")

    # Phase31 variant C: Phase28b Macro Policy, Phase29 State V, frozen Micro.
    model = dict(_variant_models(training)["C"])
    if args.value_checkpoint is not None:
        # Use this ONLY for the Phase31 C-prime value-only checkpoint.
        model["state_v"] = _checkpoint_info(args.value_checkpoint)
    checkpoints = {"base": model, "final": model}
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
        "comparison": "fixed_models_legacy_vs_geometry_cue_placement",
        "value_source": "Cprime_override" if args.value_checkpoint is not None else "C_Phase29",
        "training_git_commit": training.get("source_git_commit"),
        "training_manifest": str(args.training_manifest),
        "checkpoints": checkpoints,
        "placement_modes": {"base": "legacy", "final": "geometry"},
        "race_to": settings["race_to"],
        "break_policy": settings.get("break_policy", "alternate"),
        "pairs": args.pairs,
        "start_seed": args.start_seed,
        "max_shots_per_rack": settings["max_shots_per_rack"],
        "search": search,
        "rack_layout_split": split_record,
        "device": args.device,
    }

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
            device=args.device,
            layout_split=layout_split,
            cue_placement_mode=mode,
            **search,
        )
        for label, mode in config["placement_modes"].items()
    }
    root = args.output_dir
    if args.resume:
        if not root.is_dir():
            raise FileNotFoundError(f"Cannot resume absent evaluation: {root}")
    elif root.exists():
        raise FileExistsError(f"Refusing existing evaluation: {root}")
    else:
        root.mkdir(parents=True, exist_ok=False)

    with lock_run(root):
        config_file = root / "evaluation_config.json"
        if args.resume:
            saved = json.loads(config_file.read_text(encoding="utf-8"))
            expected = dict(config, evaluation_git_commit=saved["evaluation_git_commit"])
            if saved != expected:
                raise ValueError("Resume model/settings/placement-mode mismatch")
        else:
            write_experiment_json(config_file, config)
        summary_file = root / "summary.json"
        if summary_file.exists():
            result = json.loads(summary_file.read_text(encoding="utf-8"))
        else:
            stride = 2 * settings["race_to"]
            seeds = range(args.start_seed, args.start_seed + args.pairs * stride, stride)
            result = _play_pairs(root, config, seeds, agents, simulator_factory, layout_split)
            result["ball_in_hand_first_shots"] = _ball_in_hand_outcomes(root)
            write_experiment_json(summary_file, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training-manifest", type=Path, required=True)
    p.add_argument("--value-checkpoint", type=Path,
                   help="Optional Phase31 C-prime State V; same file on both sides")
    p.add_argument("--pairs", type=int, default=1)
    p.add_argument("--start-seed", type=int, default=1720000)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    evaluate(parse_args())
