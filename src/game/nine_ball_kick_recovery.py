"""Bounded, deterministic kick proposals and verified legal-contact recovery.

Geometric reflection is only a proposal; FastFiz events/rules decide legality.
No learned-network changes, reward modifications, or native failure relabeling.
"""
import math

import numpy as np

from src.common.table import TABLE_LENGTH, TABLE_WIDTH
from src.env.shot_geometry import BALL_RADIUS, BALL_DIAMETER, point_to_segment_distance
from src.game.nine_ball_physics_guard import InvalidPhysicalTransition, simulate_nine_ball_shot
from src.game.nine_ball_encoding_v3 import NineBallGoal
from src.micro.shot_control import PhysicalShot5D


def _shot_key(shot):
    return (
        round(shot.speed_m_s, 7), round(shot.azimuth_deg % 360.0, 7),
        round(shot.elevation_deg, 7), round(shot.tip_x_mm, 7), round(shot.tip_y_mm, 7),
    )


def _bounded_unique(shots, baseline, budget):
    seen = {_shot_key(baseline)} if baseline is not None else set()
    out = []
    for shot in shots:
        key = _shot_key(shot)
        if key not in seen:
            seen.add(key)
            out.append(shot)
            if len(out) == budget:
                break
    return out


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


def verified_kick(physical):
    """Cue-ball cushion event strictly before the first cue-object collision."""
    hits = [
        e.time_s for e in physical.events if e.kind == "BALL_COLLISION"
        and (e.ball1 == 0 or e.ball2 == 0)
    ]
    return bool(hits and any(
        e.kind == "RAIL_COLLISION" and e.ball1 == 0 and e.time_s < min(hits)
        for e in physical.events
    ))


def legal_kick_goals(simulator, rules, state, context, *, baseline=None,
                     budget=48, max_goals=4):
    """Return at most four verified legal explicit candidates and probe counts.

    Rank first by actual rack win, legal target pot and retained turn, then
    proposal order. Final choice belongs to a fresh MCTS over these goals.
    SAFETY is the existing encoding for emergency legal contact, not proof
    of a successful defensive tactic. No old root Q is attached to a new shot.
    """
    if not 1 <= budget <= 48 or not 1 <= max_goals <= 4:
        raise ValueError("kick budget 1..48, max_goals 1..4")
    target = min(state.on_table_object_balls())
    report = {"probes": 0, "invalid": 0, "legal_verified": 0, "candidates": 0}
    ranked = []
    for i, shot in enumerate(kick_proposals(state, baseline, budget)):
        report["probes"] += 1
        try:
            physical, outcome = simulate_nine_ball_shot(
                simulator, rules, state, context, target_ball=target, shot=shot,
            )
        except InvalidPhysicalTransition:
            report["invalid"] += 1
            continue
        if outcome.foul or not verified_kick(physical):
            continue
        report["legal_verified"] += 1
        win = outcome.rack_winner == state.current_player
        pot = target in outcome.newly_pocketed
        retained = outcome.rack_winner is None and not outcome.turn_changed
        ranked.append(((-int(win), -int(pot), -int(retained), i), shot))
    ranked.sort(key=lambda item: item[0])
    goals = tuple(
        NineBallGoal("SAFETY", target, explicit_shot=shot)
        for _, shot in ranked[:max_goals]
    )
    report["candidates"] = len(goals)
    return goals, report
