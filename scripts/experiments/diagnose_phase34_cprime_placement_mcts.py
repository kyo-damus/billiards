"""Phase34 replay: test whether geometry placement changes C-prime MCTS scratches.

Read the *already verified* Phase31 C-versus-C-prime disagreements and
replay the exact same pre-shot boards with the same frozen C-prime model.
Only ball-in-hand cue-placement ordering differs. Report MCTS goal,
visits/Q and physically executed one-shot foul/scratch outcomes.

Development-only, failure-focused, three selected boards. No reward,
training, policy weights, simulations, or experiment artifacts are edited.
"""
import argparse
import json
import os
from pathlib import Path

from scripts.experiments.diagnose_phase31_mcts_choices import (
    _digest, _goal_key, _rebuild_state, _root_result, _validate_evaluation,
    compare_roots,
)
from scripts.experiments.diagnose_phase31_shot_outcomes import (
    load_cases, shot_metrics,
)
from src.game.nine_ball_physics_guard import InvalidPhysicalTransition

DEFAULT_TARGETS = ("1690522:197", "1690144:40", "1690324:190")


def _select_cases(cases, targets):
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Give one or more unique SEED:ROW targets")
    for token in targets:
        parts = token.split(":")
        if len(parts) != 2 or not all(p.isdecimal() for p in parts):
            raise ValueError(f"Invalid seed-row {token!r}; expected SEED:ROW")
    indexed = {f"{c['match_seed']}:{c['row_index']}": c for c in cases}
    missing = set(targets) - set(indexed)
    if missing:
        raise ValueError(f"Missing audited diagnostic cases: {sorted(missing)}")
    return [indexed[key] for key in targets]


def _is_scratch(metrics):
    return bool(metrics.get("foul", False) and
                "cue_scratch" in metrics.get("foul_reasons", []))


def _summarize(rows, failures, targets):
    usable = [r for r in rows if r["legacy"]["physical"]["valid"]
              and r["geometry"]["physical"]["valid"]]
    return {
        "diagnostic_kind": "phase34_cprime_same_state_placement_mcts_scratch_replay",
        "requested_boards": list(targets),
        "compared_boards": len(usable),
        "failed_boards": len(failures),
        "chosen_goal_different": sum(r["comparison"]["chosen_different"] for r in usable),
        "legacy_scratch": sum(_is_scratch(r["legacy"]["physical"]["metrics"]) for r in usable),
        "geometry_scratch": sum(_is_scratch(r["geometry"]["physical"]["metrics"]) for r in usable),
        "legacy_fouls": sum(r["legacy"]["physical"]["metrics"]["foul"] for r in usable),
        "geometry_fouls": sum(r["geometry"]["physical"]["metrics"]["foul"] for r in usable),
        "scratch_avoided_by_geometry": sum(
            _is_scratch(r["legacy"]["physical"]["metrics"]) and
            not _is_scratch(r["geometry"]["physical"]["metrics"])
            for r in usable
        ),
        "new_scratch_under_geometry": sum(
            not _is_scratch(r["legacy"]["physical"]["metrics"]) and
            _is_scratch(r["geometry"]["physical"]["metrics"])
            for r in usable
        ),
        "warning": (
            "These boards were deliberately selected from C-winning games where "
            "C-prime scratched. This is not an unbiased estimate of match win rate "
            "or of how often placement prevents scratches."
        ),
    }



def _audit_root_candidates(agent, physics, rules, state, context):
    """Re-evaluate every *visited* root edge on exactly the same source board.

    Pair empirical root Q/visits with a deterministic physical execution,
    one-step State V and already-explored depth-2 responses. Never replace
    the search's chosen action or mutate its search tree. A missing edge
    rollout is reported as unknown, not assumed illegal or bad.
    """
    from scripts.experiments.diagnose_phase31_two_ply_values import analyze_edge
    from src.game.nine_ball_encoding_v3 import encode_goal_v3

    rows = []
    for i, edge in enumerate(agent.searcher.last_root.edges):
        record = {
            "index": i,
            "kind": edge.goal.kind,
            "target_ball": int(edge.goal.target_ball),
            "target_pocket": edge.goal.target_pocket,
            "visits": int(edge.visits),
            "root_q": float(edge.q) if edge.visits else None,
            "prior": float(edge.prior),
            "invalid_reason": edge.invalid_reason,
        }
        if edge.visits == 0 or edge.plan is None:
            record["first_physics"] = {
                "available": False, "reason": "not_visited_or_not_planned",
            }
        elif edge.invalid_reason is not None:
            record["first_physics"] = {
                "available": False, "reason": "root_edge_invalidated",
            }
        else:
            try:
                inspection = analyze_edge(
                    agent.searcher, physics, rules, state, context,
                    int(state.current_player),
                    encode_goal_v3(edge.goal).tolist(),
                )
                record["first_physics"] = inspection["first_physics"]
                record["first_successor_value"] = inspection["first_successor_value"]
                record["visited_second_step_responses"] = inspection["visited_second_step_responses"]
            except InvalidPhysicalTransition as exc:
                record["first_physics"] = {
                    "available": False,
                    "reason": "independent_physical_replay_rejected",
                    "error": str(exc),
                }
        rows.append(record)
    return rows


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to reuse diagnostic output: {args.output_dir}")
    if args.device == "cuda":
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not visible or "," in visible:
            raise ValueError("Select exactly one CUDA_VISIBLE_DEVICES physical GPU")
    cfg = _validate_evaluation(args.evaluation_dir)
    cases = _select_cases(
        load_cases(args.root_diagnostic_dir, args.evaluation_dir),
        args.seed_row or DEFAULT_TARGETS,
    )
    from src.env.multi_ball_fastfiz import MultiBallFastFizSimulator
    from src.game.nine_ball_mcts_agent import NineBallMCTSAgent
    from src.game.nine_ball_rack_split import load_rack_layout_split
    from src.game.nine_ball_rules import NineBallRules
    from src.game.nine_ball_physics_guard import simulate_nine_ball_shot
    from src.game.rack_state import TableGameConfig

    search = dict(cfg["search"])
    split_record = cfg.get("rack_layout_split")
    if split_record is not None:
        if _digest(split_record["path"]) != split_record["sha256"]:
            raise ValueError("Recorded rack-layout split SHA-256 differs")
        search["layout_split"] = load_rack_layout_split(split_record["path"])
    ck = cfg["checkpoints"]["final"]
    models = {
        mode: NineBallMCTSAgent(
            ck["micro"]["path"],
            macro_policy_checkpoint=ck["policy"]["path"],
            state_value_checkpoint=ck["state_v"]["path"],
            cue_placement_mode=mode,
            device=args.device,
            **search,
        )
        for mode in ("legacy", "geometry")
    }
    physics = MultiBallFastFizSimulator(TableGameConfig.nine_ball_inventory())
    rules = NineBallRules(wpa_break_rules=search["wpa_break_rules"])
    if search["wpa_break_rules"]:
        physics.require_head_string_crossings()

    rows, failures = [], []
    for case in cases:
        key = f"{case['match_seed']}:{case['row_index']}"
        state, context, position = _rebuild_state(case)
        by_mode = {}
        try:
            for mode in ("legacy", "geometry"):
                agent = models[mode]
                root = _root_result(agent, state, context, position)
                if mode == "legacy":
                    expected = case["expected"]["final"]
                    if (_goal_key(root["chosen_goal_v3"]) != _goal_key(expected["chosen_goal_v3"])
                            or [c["visits"] for c in root["candidates"]]
                            != [c["visits"] for c in expected["candidates"]]
                            or [_goal_key(c["goal_v3"]) for c in root["candidates"]]
                            != [_goal_key(c["goal_v3"]) for c in expected["candidates"]]):
                        raise ValueError(f"Legacy MCTS does not reproduce prior C-prime root: {key}")
                plan = agent.searcher.last_plan
                if plan is None or plan.shot is None:
                    raise ValueError(f"Nonphysical root choice: {mode} {key}")
                physical, outcome = simulate_nine_ball_shot(
                    physics, rules, state, context,
                    target_ball=plan.target_ball, shot=plan.shot,
                    declared_push_out=(plan.macro_goal.kind == "PUSH_OUT"),
                )
                metrics = shot_metrics(state, context, plan, physical, outcome)
                if mode == "legacy":
                    original = case["logged_rule_result"]
                    if (original is None
                            or metrics["foul"] != original["foul"]
                            or metrics["newly_pocketed"] != original["newly_pocketed"]
                            or metrics["rack_winner"] != original["rack_winner"]
                            or metrics["turn_changed"] != original["turn_changed"]):
                        raise ValueError(f"Legacy shot not physically reproduced: {key}")
                    prior_shot = case["logged_action"]
                    actual = plan.shot.to_fastfiz_kwargs()
                    if any(abs(float(actual[k]) - float(prior_shot[k])) >
                           1e-5 + 1e-6 * abs(float(prior_shot[k]))
                           for k in actual):
                        raise ValueError(f"Legacy physical controls differ from log: {key}")
                    if not _is_scratch(metrics):
                        raise ValueError(f"Expected historic C-prime scratch: {key}")
                by_mode[mode] = {
                    "root": root,
                    "physical": {"valid": True, "metrics": metrics},
                }
                if args.audit_all_root_edges:
                    by_mode[mode]["candidate_audit"] = _audit_root_candidates(
                        agent, physics, rules, state, context,
                    )
        except (InvalidPhysicalTransition, ValueError) as exc:
            failures.append({"board": key, "type": type(exc).__name__, "error": str(exc)})
            print(f"board={key} INVALID/NOT_REPRODUCED {exc}", flush=True)
            continue
        comp = compare_roots(by_mode["legacy"]["root"], by_mode["geometry"]["root"])
        if not comp["candidate_sets_equal"] or comp["maximum_prior_difference"] > 1e-6:
            raise ValueError(f"Root candidate/prior mismatch not explained by placement: {key}")
        row = {"board": key, "acting_player": int(state.current_player),
               "comparison": comp, **by_mode}
        rows.append(row)
        print(
            f"board={key} changed={comp['chosen_different']} "
            f"legacy={by_mode['legacy']['physical']['metrics']['foul_reasons']} "
            f"geometry={by_mode['geometry']['physical']['metrics']['foul_reasons']}",
            flush=True,
        )

    if not rows:
        raise RuntimeError("No physically reproducible board comparisons; no output saved")
    summary = _summarize(rows, failures, args.seed_row or DEFAULT_TARGETS)
    summary["source_evaluation"] = str(args.evaluation_dir)
    summary["root_diagnostic"] = str(args.root_diagnostic_dir)
    summary["model_sha256"] = {
        name: ck[name]["sha256"] for name in ("micro", "policy", "state_v")
    }
    summary["placement_modes"] = ["legacy", "geometry"]
    summary["audit_all_root_edges"] = bool(args.audit_all_root_edges)
    summary["mcts_search"] = cfg["search"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "details.json").write_text(
        json.dumps({"cases": rows, "errors": failures}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation-dir", required=True, type=Path)
    p.add_argument("--root-diagnostic-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--seed-row", action="append",
                   help="Repeat SEED:ROW (default: three known Phase31 scratches)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--audit-all-root-edges", action="store_true",
        help="Physically inspect all visited root candidates and depth-2 responses",
    )
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
