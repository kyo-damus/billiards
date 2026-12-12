"""Offline Phase37 legal-shot recovery on Phase36 guard fallback states.

Compare the actual frozen-agent foul to two bounded deterministic proposal
sets: perturb the executed 5-D Micro shot, and use geometry-based aim
proposals. All candidates are independently executed from the same logged
board using FastFiz and unchanged nine-ball rules. No training or MCTS
behavior changes; no held-out match-strength claim.
"""
import argparse
import json
import math
import random
from dataclasses import replace
from pathlib import Path

from scripts.experiments.diagnose_phase31_mcts_choices import _rebuild_state
from src.game.nine_ball_encoding_v3 import NineBallGoal, direct_pocket_candidates, reference_angle_deg
from src.game.nine_ball_physics_guard import InvalidPhysicalTransition, simulate_nine_ball_shot
from src.micro.shot_control import PhysicalShot5D

METHODS = ("micro_local", "geometry")


def _from_logged(action):
    return PhysicalShot5D(
        speed_m_s=float(action["power"]),
        azimuth_deg=float(action["angle"]),
        elevation_deg=float(action["cue_elevation_deg"]),
        tip_x_mm=float(action["tip_x_mm"]),
        tip_y_mm=float(action["tip_y_mm"]),
    )


def _shot_key(shot):
    return (
        round(shot.speed_m_s, 7), round(shot.azimuth_deg % 360.0, 7),
        round(shot.elevation_deg, 7), round(shot.tip_x_mm, 7), round(shot.tip_y_mm, 7),
    )


def _bounded_unique(shots, baseline, budget):
    seen = {_shot_key(baseline)}
    out = []
    for shot in shots:
        key = _shot_key(shot)
        if key not in seen:
            seen.add(key)
            out.append(shot)
            if len(out) == budget:
                break
    return out


def local_proposals(baseline, budget=24):
    """Local corrections to the executed actor shot, including spin/elevation."""
    def speed(factor):
        return min(3.0, max(0.5, baseline.speed_m_s * factor))

    shots = [
        replace(baseline, azimuth_deg=baseline.azimuth_deg + delta)
        for delta in (-1, 1, -2, 2, -4, 4)
    ]
    shots += [
        replace(baseline, speed_m_s=speed(factor)) for factor in (0.65, 1.35)
    ]
    shots += [
        replace(baseline, tip_x_mm=0.0, tip_y_mm=0.0),
        replace(baseline, elevation_deg=3.0, tip_x_mm=0.0, tip_y_mm=0.0),
        replace(baseline, elevation_deg=10.0, tip_x_mm=0.0, tip_y_mm=0.0),
        replace(baseline, tip_x_mm=0.0),
        replace(baseline, tip_y_mm=0.0),
        replace(baseline, tip_x_mm=baseline.tip_x_mm * 0.5,
                tip_y_mm=baseline.tip_y_mm * 0.5),
    ]
    shots += [
        replace(baseline, azimuth_deg=baseline.azimuth_deg + delta,
                speed_m_s=speed(factor), elevation_deg=3.0,
                tip_x_mm=0.0, tip_y_mm=0.0)
        for delta in (0, -2, 2, -5, 5) for factor in (0.7, 1.3)
    ]
    return _bounded_unique(shots, baseline, budget)


def geometry_proposals(state, baseline, budget=24):
    """Aim at visible pocket ghosts or at/around the lowest-ball center.

    This is a bounded legal-contact probe, not a guarantee of safety play.
    No banking or kick-search oracle is assumed.
    """
    target = min(state.on_table_object_balls())
    cue = state.ball_positions[state.array_index_for_ball(0)]
    ball = state.ball_positions[state.array_index_for_ball(target)]
    angle = math.degrees(math.atan2(float(ball[1] - cue[1]), float(ball[0] - cue[0])))
    direct = []
    for pocket in direct_pocket_candidates(state, target):
        goal = NineBallGoal("DIRECT_ATTACK", target, pocket)
        try:
            heading = reference_angle_deg(state, goal)
        except ValueError:
            continue
        direct.append(heading)
    contact = [
        PhysicalShot5D(speed, angle + delta, 3.0, 0.0, 0.0)
        for delta in (0, -2, 2, -5, 5, -10, 10)
        for speed in (1.4, 2.5)
    ]
    pots = [
        PhysicalShot5D(speed, heading, 3.0, 0.0, 0.0)
        for speed in (1.4, 2.5) for heading in direct
    ]
    # Interleave pot and contact alternatives so both receive a budget.
    shots = []
    for i in range(max(len(contact), len(pots))):
        if i < len(pots):
            shots.append(pots[i])
        if i < len(contact):
            shots.append(contact[i])
    shots += [
        PhysicalShot5D(speed, angle + delta, 10.0, 0.0, 0.0)
        for delta in (0, -8, 8, -15, 15) for speed in (1.0, 2.8)
    ]
    return _bounded_unique(shots, baseline, budget)


def _collect_cases(directory, per_side, seed):
    """At most one randomly sampled eligible board per match and model first.

    If needed, use remaining distinct boards to fill the prespecified quota.
    Selection is independent of the proposed recovery's results.
    """
    by_side = {"base": {}, "final": {}}
    for path in sorted(directory.glob("seed_*_break_*.json")):
        game = json.loads(path.read_text())
        if not game["match_finished"]:
            raise ValueError(f"Source match not completed: {path}")
        players = game["player_models"]
        for index, row in enumerate(game["trajectory"]):
            if "physical" not in row or row["state"]["break_shot"]:
                continue
            action = row["chosen_action"]
            search = action.get("macro_search") or {}
            kind = action["goal_label"].removesuffix("_MCTS_V3")
            if (kind not in ("DIRECT_ATTACK", "SAFETY")
                    or row["state"]["ball_in_hand"]
                    or row["rule_context"]["pending_choice"] is not None
                    or not search.get("root_foul_guard_fallback", False)
                    or not row["rule_result"]["foul"]):
                continue
            side = players[row["player"]]
            by_side[side].setdefault(path.name, []).append({
                "side": side, "file": path.name, "row_index": index,
                "kind": kind, **row,
            })
    rng = random.Random(seed)
    selected = []
    population = {}
    for side, groups in by_side.items():
        names = sorted(groups)
        rng.shuffle(names)
        first, remaining = [], []
        for name in names:
            rows = groups[name][:]
            rng.shuffle(rows)
            first.append(rows[0])
            remaining.extend(rows[1:])
        population[side] = len(first) + len(remaining)
        rng.shuffle(remaining)
        chosen = (first + remaining)[:per_side]
        if len(chosen) != per_side:
            raise ValueError(f"Only {len(chosen)} eligible {side} cases; requested {per_side}")
        selected.extend(chosen)
    return selected, population


def _physical_trial(simulator, rules, state, context, target, shot):
    try:
        _, outcome = simulate_nine_ball_shot(
            simulator, rules, state, context, target_ball=target, shot=shot,
        )
    except InvalidPhysicalTransition as exc:
        return {"valid": False, "error": str(exc), "shot": shot.to_fastfiz_kwargs()}
    return {
        "valid": True, "shot": shot.to_fastfiz_kwargs(),
        "foul": bool(outcome.foul), "foul_reasons": list(outcome.foul_reasons),
        "newly_pocketed": list(outcome.newly_pocketed),
        "legal_target_pot": not outcome.foul and target in outcome.newly_pocketed,
        "turn_changed": bool(outcome.turn_changed),
        "rack_winner": outcome.rack_winner,
        "kept_turn_or_won_rack": not outcome.foul and (
            outcome.rack_winner == state.current_player or
            (outcome.rack_winner is None and not outcome.turn_changed)
        ),
    }


def _legal(trial):
    return trial["valid"] and not trial["foul"]


def _method_summary(trials):
    return {
        "attempts": len(trials),
        "native_invalid": sum(not x["valid"] for x in trials),
        "legal_count": sum(_legal(x) for x in trials),
        "has_legal": any(_legal(x) for x in trials),
        "has_legal_target_pot": any(x.get("legal_target_pot", False) for x in trials),
        "has_legal_retention": any(x.get("kept_turn_or_won_rack", False) for x in trials),
    }


def _aggregate(rows):
    out = {"boards": len(rows)}
    for method in METHODS:
        summaries = [row["methods"][method]["summary"] for row in rows]
        out[method] = {
            "attempts": sum(s["attempts"] for s in summaries),
            "native_invalid": sum(s["native_invalid"] for s in summaries),
            "boards_with_legal_shot": sum(s["has_legal"] for s in summaries),
            "boards_with_legal_target_pot": sum(s["has_legal_target_pot"] for s in summaries),
            "boards_with_legal_retention": sum(s["has_legal_retention"] for s in summaries),
        }
    out["union_boards_with_legal_shot"] = sum(
        any(row["methods"][method]["summary"]["has_legal"] for method in METHODS)
        for row in rows
    )
    out["neither_has_legal"] = len(rows) - out["union_boards_with_legal_shot"]
    return out


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing existing output: {args.output_dir}")
    if not 1 <= args.per_side <= 64 or not 1 <= args.budget <= 24:
        raise ValueError("per-side must be 1..64 and budget 1..24")
    config = json.loads((args.evaluation_dir / "evaluation_config.json").read_text())
    summary = json.loads((args.evaluation_dir / "summary.json").read_text())
    if config["comparison"] != "phase35_value_only_guarded":
        raise ValueError("Use the completed Phase36 guarded State-V-only evaluation")
    if (summary["overall"]["completed"] != summary["overall"]["matches"]
            or summary["overall"]["matches"] != 2 * config["pairs"]):
        raise ValueError("Expected a fully completed Phase36 evaluation")
    if config["agent_modes"]["base"] != config["agent_modes"]["final"] or not config["agent_modes"]["base"]["root_foul_guard"]:
        raise ValueError("Source evaluation must use identical guard-enabled modes")
    if not config["search"]["wpa_break_rules"]:
        raise ValueError("Source must use the same WPA rule implementation")
    for key in ("micro", "policy"):
        if config["checkpoints"]["base"][key]["sha256"] != config["checkpoints"]["final"][key]["sha256"]:
            raise ValueError("Source models differ in more than State V")

    cases, population = _collect_cases(args.evaluation_dir, args.per_side, args.seed)
    from src.env.multi_ball_fastfiz import MultiBallFastFizSimulator
    from src.game.nine_ball_rules import NineBallRules
    from src.game.rack_state import TableGameConfig

    physics = MultiBallFastFizSimulator(TableGameConfig.nine_ball_inventory())
    physics.require_head_string_crossings()
    rules = NineBallRules(wpa_break_rules=True)
    rows = []
    for case in cases:
        state, context, _ = _rebuild_state(case)
        target = min(state.on_table_object_balls())
        if int(case["chosen_action"]["target_ball"]) != target:
            raise ValueError("Logged target is not the lowest-numbered ball")
        old = _from_logged(case["chosen_action"])
        original = _physical_trial(physics, rules, state, context, target, old)
        expected = case["rule_result"]
        if not original["valid"] or any(
            original[k] != expected[k] for k in (
                "foul", "foul_reasons", "newly_pocketed", "rack_winner", "turn_changed",
            )
        ):
            raise ValueError(f"Logged fallback does not reproduce: {case['file']}:{case['row_index']}")
        proposals = {
            "micro_local": local_proposals(old, args.budget),
            "geometry": geometry_proposals(state, old, args.budget),
        }
        methods = {}
        for method, shots in proposals.items():
            trials = [
                _physical_trial(physics, rules, state, context, target, shot)
                for shot in shots
            ]
            methods[method] = {"summary": _method_summary(trials), "trials": trials}
        rows.append({
            "side": case["side"], "file": case["file"], "row_index": case["row_index"],
            "kind": case["kind"], "target": target,
            "baseline": original, "methods": methods,
        })
        print(
            f"{case['side']} {case['file']}:{case['row_index']} "
            f"original={original['foul_reasons']} "
            f"local_legal={methods['micro_local']['summary']['legal_count']} "
            f"geometry_legal={methods['geometry']['summary']['legal_count']}",
            flush=True,
        )
    result = {
        "diagnostic_kind": "phase37_same_board_bounded_legal_shot_recovery",
        "source_evaluation": str(args.evaluation_dir),
        "source_checkpoints": config["checkpoints"],
        "eligible_population": population,
        "sample_seed": args.seed,
        "requested_per_side": args.per_side,
        "max_proposals_per_method_per_board": args.budget,
        "overall": _aggregate(rows),
        "by_side": {
            side: _aggregate([r for r in rows if r["side"] == side])
            for side in ("base", "final")
        },
        "warning": (
            "Selected only known non-break guard fallback fouls. Coverage is "
            "the fraction of these sampled boards with at least one legal "
            "proposal, not the per-shot success rate of a learned policy. "
            "Geometry and local proposal sets can overlap and have unequal "
            "sizes after deduplication; no match win or training claim."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    (args.output_dir / "details.json").write_text(
        json.dumps({"cases": rows}, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--per-side", type=int, default=16)
    p.add_argument("--budget", type=int, default=24)
    p.add_argument("--seed", type=int, default=37001)
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
