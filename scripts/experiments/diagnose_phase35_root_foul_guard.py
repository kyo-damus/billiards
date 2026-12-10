"""Phase35: isolated root-foul-guard replay on the three Phase31 C-prime boards.

The same C-prime Macro, Micro and State V weights, geometry cue placement,
MCTS budget and physical rules are used for both agents. The only change
is a root decision constraint against physically confirmed fouls.
Original Phase31/34 artifacts are read-only. Test cases are deliberately
failure-selected, not a general performance estimate.
"""
import argparse
import json
import os
from pathlib import Path

from scripts.experiments.diagnose_phase31_mcts_choices import (
    _digest, _goal_key, _rebuild_state, _root_result, _validate_evaluation,
    compare_roots,
)
from scripts.experiments.diagnose_phase31_shot_outcomes import load_cases, shot_metrics
from scripts.experiments.diagnose_phase34_cprime_placement_mcts import (
    DEFAULT_TARGETS, _is_scratch, _select_cases,
)


def _assert_original_reproduced(key, current, prior, metrics):
    expected = prior["geometry"]
    original = expected["root"]
    if (
        _goal_key(current["chosen_goal_v3"]) != _goal_key(original["chosen_goal_v3"])
        or [c["visits"] for c in current["candidates"]]
        != [c["visits"] for c in original["candidates"]]
        or [_goal_key(c["goal_v3"]) for c in current["candidates"]]
        != [_goal_key(c["goal_v3"]) for c in original["candidates"]]
    ):
        raise ValueError(f"Original Phase34 geometry root differs: {key}")
    old = expected["physical"]["metrics"]
    for attr in ("foul", "foul_reasons", "newly_pocketed", "turn_changed"):
        if metrics[attr] != old[attr]:
            raise ValueError(f"Original Phase34 geometry shot differs in {attr}: {key}")


def _stats(rows):
    return {
        "boards": len(rows),
        "baseline_scratches": sum(_is_scratch(r["baseline"]["physical"]) for r in rows),
        "guard_scratches": sum(_is_scratch(r["guard"]["physical"]) for r in rows),
        "avoided_scratches": sum(
            _is_scratch(r["baseline"]["physical"]) and
            not _is_scratch(r["guard"]["physical"])
            for r in rows
        ),
        "new_scratches": sum(
            not _is_scratch(r["baseline"]["physical"]) and
            _is_scratch(r["guard"]["physical"])
            for r in rows
        ),
        "guard_changed_goal": sum(r["comparison"]["chosen_different"] for r in rows),
        "guard_active": sum(r["guard"]["search"]["root_foul_guard_applied"] for r in rows),
        "all_candidates_foul_fallback": sum(
            r["guard"]["search"]["root_foul_guard_fallback"] for r in rows
        ),
    }


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing existing diagnostic directory: {args.output_dir}")
    if args.device == "cuda":
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not gpu or "," in gpu:
            raise ValueError("Select exactly one CUDA_VISIBLE_DEVICES GPU")
    cfg = _validate_evaluation(args.evaluation_dir)
    phase34 = json.loads((args.phase34_diagnostic_dir / "details.json").read_text())
    prior_by_key = {row["board"]: row for row in phase34["cases"]}
    targets = args.seed_row or DEFAULT_TARGETS
    cases = _select_cases(
        load_cases(args.root_diagnostic_dir, args.evaluation_dir),
        targets,
    )
    missing = set(targets) - set(prior_by_key)
    if missing:
        raise ValueError(f"Prior Phase34 results missing cases: {sorted(missing)}")

    from src.env.multi_ball_fastfiz import MultiBallFastFizSimulator
    from src.game.nine_ball_mcts_agent import NineBallMCTSAgent
    from src.game.nine_ball_physics_guard import simulate_nine_ball_shot
    from src.game.nine_ball_rack_split import load_rack_layout_split
    from src.game.nine_ball_rules import NineBallRules
    from src.game.rack_state import TableGameConfig

    search = dict(cfg["search"])
    split_record = cfg.get("rack_layout_split")
    if split_record is not None:
        if _digest(split_record["path"]) != split_record["sha256"]:
            raise ValueError("Rack-layout SHA-256 mismatch")
        search["layout_split"] = load_rack_layout_split(split_record["path"])
    ck = cfg["checkpoints"]["final"]
    models = {
        label: NineBallMCTSAgent(
            ck["micro"]["path"],
            macro_policy_checkpoint=ck["policy"]["path"],
            state_value_checkpoint=ck["state_v"]["path"],
            cue_placement_mode="geometry",
            root_foul_guard=(label == "guard"),
            device=args.device,
            **search,
        )
        for label in ("baseline", "guard")
    }
    physics = MultiBallFastFizSimulator(TableGameConfig.nine_ball_inventory())
    rules = NineBallRules(wpa_break_rules=search["wpa_break_rules"])
    if search["wpa_break_rules"]:
        physics.require_head_string_crossings()

    result = []
    for case in cases:
        key = f"{case['match_seed']}:{case['row_index']}"
        state, context, position = _rebuild_state(case)
        outcomes = {}
        for label in ("baseline", "guard"):
            agent = models[label]
            root = _root_result(agent, state, context, position)
            report = agent.searcher.last_report
            plan = agent.searcher.last_plan
            if plan is None or plan.shot is None:
                raise ValueError(f"No physical selected shot for {key} {label}")
            physical, outcome = simulate_nine_ball_shot(
                physics, rules, state, context,
                target_ball=plan.target_ball, shot=plan.shot,
                declared_push_out=plan.macro_goal.kind == "PUSH_OUT",
            )
            metrics = shot_metrics(state, context, plan, physical, outcome)
            if label == "baseline":
                _assert_original_reproduced(key, root, prior_by_key[key], metrics)
            if report["root_foul_guard"] != (label == "guard"):
                raise ValueError("Guard not enabled exactly as requested")
            if label == "guard" and report["root_foul_guard_applied"] and metrics["foul"]:
                raise ValueError(f"Guard selected a confirmed physical foul: {key}")
            outcomes[label] = {
                "root": root,
                "physical": metrics,
                "search": {
                    "root_foul_guard": report["root_foul_guard"],
                    "root_foul_guard_applied": report["root_foul_guard_applied"],
                    "root_foul_guard_fallback": report["root_foul_guard_fallback"],
                    "root_observed_foul": report["root_observed_foul"],
                    "root_observed_foul_reasons": report["root_observed_foul_reasons"],
                },
            }
        comp = compare_roots(outcomes["baseline"]["root"], outcomes["guard"]["root"])
        if not comp["candidate_sets_equal"] or comp["maximum_prior_difference"] > 1e-6:
            raise ValueError(f"MCTS root candidate/prior drift: {key}")
        if comp["normalized_visit_l1"] > 1e-9:
            raise ValueError(f"Guard unexpectedly changed search visits: {key}")
        result.append({"board": key, "comparison": comp, **outcomes})
        print(
            f"board={key} guard_goal_changed={comp['chosen_different']} "
            f"baseline={outcomes['baseline']['physical']['foul_reasons']} "
            f"guard={outcomes['guard']['physical']['foul_reasons']}",
            flush=True,
        )
    summary = {
        "diagnostic_kind": "phase35_cprime_geometry_root_foul_guard_ablated",
        **_stats(result),
        "source_evaluation": str(args.evaluation_dir),
        "root_diagnostic": str(args.root_diagnostic_dir),
        "phase34_diagnostic": str(args.phase34_diagnostic_dir),
        "model_sha256": {key: ck[key]["sha256"] for key in ("micro", "policy", "state_v")},
        "search": cfg["search"],
        "warning": (
            "Three selected C-prime failure states; no match-win estimate. "
            "The experimental guard may reject strategically intentional fouls. "
            "No model training, prior, visits, or physical dynamics changed."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "details.json").write_text(
        json.dumps({"cases": result}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation-dir", type=Path, required=True)
    p.add_argument("--root-diagnostic-dir", type=Path, required=True)
    p.add_argument("--phase34-diagnostic-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed-row", action="append")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
