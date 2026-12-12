"""Phase37b: one-cushion kick and cue-clearance diagnostic on Phase37 boards.

Replay the exact previously sampled boards. Diagnose native errors from the
saved trials, and compare bounded direct elevation retries versus reflected
one-cushion aim proposals. This is offline; no MCTS or model update.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from scripts.experiments.diagnose_phase31_mcts_choices import _rebuild_state
from scripts.experiments.diagnose_phase37_legal_shot_recovery import (
    _bounded_unique, _from_logged, _physical_trial, _method_summary,
)
from src.common.table import TABLE_LENGTH, TABLE_WIDTH
from src.env.shot_geometry import BALL_RADIUS, BALL_DIAMETER, point_to_segment_distance
from src.game.nine_ball_physics_guard import (
    InvalidPhysicalTransition, is_cue_stick_collision, simulate_nine_ball_shot,
)
from src.micro.shot_control import PhysicalShot5D


def one_rail_paths(cue, target):
    """Approximate specular reflection at ball-center cushion boundaries."""
    cue = np.asarray(cue, dtype=float)
    target = np.asarray(target, dtype=float)
    low = np.array([BALL_RADIUS, BALL_RADIUS])
    high = np.array([TABLE_WIDTH - BALL_RADIUS, TABLE_LENGTH - BALL_RADIUS])
    paths = []
    for axis in (0, 1):
        for wall in (low[axis], high[axis]):
            image = target.copy()
            image[axis] = 2 * wall - target[axis]
            direction = image - cue
            if abs(direction[axis]) < 1e-10:
                continue
            t = (wall - cue[axis]) / direction[axis]
            if not 0 < t < 1:
                continue
            bounce = cue + t * direction
            cross = 1 - axis
            # Exclude degenerate corner rebounds, not all pocket mouths.
            if not low[cross] + 0.03 < bounce[cross] < high[cross] - 0.03:
                continue
            heading = math.degrees(math.atan2(direction[1], direction[0]))
            paths.append((axis, float(wall), bounce, heading,
                          float(np.linalg.norm(direction))))
    return paths


def _geometry(state):
    target = min(state.on_table_object_balls())
    cue = state.ball_positions[state.array_index_for_ball(0)].astype(float)
    ball = state.ball_positions[state.array_index_for_ball(target)].astype(float)
    obstacles = [
        state.ball_positions[state.array_index_for_ball(n)].astype(float)
        for n in state.on_table_object_balls() if n != target
    ]
    return cue, ball, obstacles


def _clearance(obstacles, a, b):
    return min((point_to_segment_distance(p, a, b) for p in obstacles),
               default=float("inf"))


def kick_proposals(state, baseline, budget=48):
    """Prefer clear reflected paths, but retain obstructed ones as probes.

    Real cushion friction/spin and pocket jaws violate specular geometry.
    FastFiz, not geometry, determines legality.
    """
    cue, ball, obstacles = _geometry(state)
    ranked = []
    for axis, wall, bounce, heading, distance in one_rail_paths(cue, ball):
        clearance = min(_clearance(obstacles, cue, bounce),
                        _clearance(obstacles, bounce, ball),
                        point_to_segment_distance(ball, cue, bounce))
        ranked.append((clearance < BALL_DIAMETER, distance, axis, wall, heading))
    ranked.sort()
    # Round-robin across rails: spend the first trials on distinct paths.
    shots = [
        PhysicalShot5D(speed, heading + offset, elevation, 0.0, 0.0)
        for elevation, speed, offset in (
            (3.0, 2.5, 0), (3.0, 1.7, 0), (3.0, 3.0, 0),
            (3.0, 2.5, -2), (3.0, 2.5, 2),
            (3.0, 2.5, -5), (3.0, 2.5, 5),
            (20.0, 2.5, 0), (35.0, 2.5, 0),
            (10.0, 3.0, -3), (10.0, 3.0, 3),
            (50.0, 3.0, 0),
        )
        for _, _, _, _, heading in ranked
    ]
    return _bounded_unique(shots, baseline, budget)


def clearance_proposals(previous, baseline, budget=24):
    """Revisit saved native cue-stick-collision proposals at higher elevation."""
    blocked = []
    for method in ("geometry", "micro_local"):
        for trial in previous["methods"][method]["trials"]:
            if (not trial["valid"] and
                    "native precondition=128, placement=0;" in trial.get("error", "")):
                blocked.append(_from_logged(trial["shot"]))
    # Ensure distinct base controls before allocating elevation retries.
    unique = _bounded_unique(blocked, baseline, budget)
    shots = [
        PhysicalShot5D(max(shot.speed_m_s, 2.2), shot.azimuth_deg,
                       elevation, 0.0, 0.0)
        for elevation in (20.0, 35.0, 50.0, 69.0)
        for shot in unique if elevation > shot.elevation_deg
    ]
    # Distribute a bounded budget among elevation levels as well as aims.
    if len(shots) > budget:
        indices = np.linspace(0, len(shots) - 1, budget, dtype=int)
        shots = [shots[i] for i in indices]
    return _bounded_unique(shots, baseline, budget)


def _trial(simulator, rules, state, context, target, shot):
    try:
        physical, outcome = simulate_nine_ball_shot(
            simulator, rules, state, context, target_ball=target, shot=shot,
        )
    except InvalidPhysicalTransition as exc:
        return {"valid": False, "error": str(exc),
                "cue_stick_collision": is_cue_stick_collision(exc)}
    hits = [
        e.time_s for e in physical.events if e.kind == "BALL_COLLISION"
        and (e.ball1 == 0 or e.ball2 == 0)
    ]
    # First cue-ball/object collision, not the first collision anywhere.
    rails = [e.time_s for e in physical.events
             if e.kind == "RAIL_COLLISION" and e.ball1 == 0]
    actual_kick = bool(hits and any(t < min(hits) for t in rails))
    return {
        "valid": True, "shot": shot.to_fastfiz_kwargs(),
        "foul": bool(outcome.foul), "foul_reasons": list(outcome.foul_reasons),
        "legal_target_pot": not outcome.foul and target in outcome.newly_pocketed,
        "kept_turn_or_won_rack": not outcome.foul and (
            outcome.rack_winner == state.current_player or
            (outcome.rack_winner is None and not outcome.turn_changed)
        ),
        "actual_kick": actual_kick,
    }


def _error_counts(previous):
    errors = Counter()
    for method in previous["methods"].values():
        for t in method["trials"]:
            if not t["valid"]:
                errors[t.get("error", "unknown")] += 1
    return errors


def _summary(rows):
    out = {"boards": len(rows)}
    for method in ("clearance", "kick"):
        results = [r[method]["summary"] for r in rows]
        out[method] = {
            "attempts": sum(r["attempts"] for r in results),
            "invalid": sum(r["native_invalid"] for r in results),
            "boards_with_legal": sum(r["has_legal"] for r in results),
            "boards_with_legal_pot": sum(r["has_legal_target_pot"] for r in results),
            "boards_with_legal_retention": sum(r["has_legal_retention"] for r in results),
        }
    out["boards_with_legal_verified_kick"] = sum(
        any(t["valid"] and not t["foul"] and t["actual_kick"]
            for t in r["kick"]["trials"]) for r in rows
    )
    out["previous_legal"] = sum(r["previous_legal"] for r in rows)
    out["newly_recovered"] = sum(
        not r["previous_legal"] and any(r[m]["summary"]["has_legal"]
                                       for m in ("clearance", "kick"))
        for r in rows
    )
    out["union_legal"] = out["previous_legal"] + out["newly_recovered"]
    out["still_unresolved"] = len(rows) - out["union_legal"]
    out["direct_center_path_blocked"] = sum(r["direct_center_path_blocked"] for r in rows)
    return out


def run(args):
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing existing output: {args.output_dir}")
    if not 1 <= args.kick_budget <= 48 or not 1 <= args.clearance_budget <= 24:
        raise ValueError("kick budget 1..48, clearance budget 1..24")
    summary = json.loads((args.phase37_dir / "summary.json").read_text())
    prior = json.loads((args.phase37_dir / "details.json").read_text())["cases"]
    if summary["diagnostic_kind"] != "phase37_same_board_bounded_legal_shot_recovery":
        raise ValueError("Expected Phase37 recovery diagnostic")
    source = Path(summary["source_evaluation"])
    if len(prior) != summary["overall"]["boards"]:
        raise ValueError("Prior case count differs")
    from src.env.multi_ball_fastfiz import MultiBallFastFizSimulator
    from src.game.nine_ball_rules import NineBallRules
    from src.game.rack_state import TableGameConfig
    physics = MultiBallFastFizSimulator(TableGameConfig.nine_ball_inventory())
    physics.require_head_string_crossings()
    rules = NineBallRules(wpa_break_rules=True)

    rows, errors = [], Counter()
    for previous in prior:
        path = source / previous["file"]
        if not path.resolve().is_relative_to(source.resolve()):
            raise ValueError("Unexpected source path")
        game = json.loads(path.read_text())
        case = game["trajectory"][previous["row_index"]]
        if game["player_models"][case["player"]] != previous["side"]:
            raise ValueError("Source player differs")
        state, context, _ = _rebuild_state(case)
        baseline = _from_logged(case["chosen_action"])
        target = min(state.on_table_object_balls())
        reproduced = _physical_trial(physics, rules, state, context, target, baseline)
        if reproduced != previous["baseline"]:
            raise ValueError(f"Prior physical baseline not reproduced: {path}:{previous['row_index']}")
        errors.update(_error_counts(previous))
        cue, ball, obstacles = _geometry(state)
        blocked = _clearance(obstacles, cue, ball) < BALL_DIAMETER
        row = {
            "side": previous["side"], "file": previous["file"],
            "row_index": previous["row_index"],
            "direct_center_path_blocked": blocked,
            "previous_legal": any(m["summary"]["has_legal"]
                                  for m in previous["methods"].values()),
        }
        for method, proposals in (
            ("clearance", clearance_proposals(previous, baseline, args.clearance_budget)),
            ("kick", kick_proposals(state, baseline, args.kick_budget)),
        ):
            trials = [_trial(physics, rules, state, context, target, shot)
                      for shot in proposals]
            row[method] = {"summary": _method_summary(trials), "trials": trials}
        rows.append(row)
        print(f"{row['side']} {row['file']}:{row['row_index']} "
              f"blocked={blocked} previous={row['previous_legal']} "
              f"clearance={row['clearance']['summary']['has_legal']} "
              f"kick={row['kick']['summary']['has_legal']}", flush=True)

    result = {
        "diagnostic_kind": "phase37b_same_board_kick_clearance",
        "source_phase37": str(args.phase37_dir),
        "budgets": {"kick": args.kick_budget, "clearance": args.clearance_budget},
        "phase37_invalid_error_counts": dict(errors.most_common()),
        "overall": _summary(rows),
        "previously_unresolved": _summary([r for r in rows if not r["previous_legal"]]),
        "warning": (
            "Development-only repeated failure-selected boards. Direct-center "
            "obstruction is a geometry proxy. Kick proposals are not all verified "
            "kicks; actual_kick requires a cue rail event before cue-object contact. "
            "Clearance retries change elevation/speed/spin together; no isolated "
            "elevation-effect or match-win claim."
        ),
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (args.output_dir / "details.json").write_text(json.dumps({"cases": rows}, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase37-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--kick-budget", type=int, default=48)
    p.add_argument("--clearance-budget", type=int, default=24)
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
