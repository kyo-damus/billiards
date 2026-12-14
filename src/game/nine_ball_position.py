"""Generate cue-stop goals from legal nine-ball shot outcomes."""

from functools import partial
from itertools import product

import numpy as np

from src.common.table import POCKET_POSITIONS
from src.env.shot_geometry import ghost_ball_position
from src.game.nine_ball_encoding_v3 import (
    NineBallGoal, direct_pocket_candidates, generate_nine_ball_goals,
    reference_angle_deg,
)
from src.game.nine_ball_physics_guard import (
    InvalidPhysicalTransition, simulate_nine_ball_shot,
)
from src.micro.shot_control import Shot5DDecoder


POSITION_RADIUS_M = 0.10
_DECODER = Shot5DDecoder()
# Nine proposals per current pocket, inside the Micro action space.
# Vary speed and follow/draw around the ghost-ball aiming direction.
_PROBES = tuple(
    (speed, 0.0, -0.8, 0.0, tip_y)
    for speed, tip_y in product((-0.6, 0.0, 0.6), (0.0, -0.4, 0.4))
)


def continues_to_next_ball(next_ball, outcome):
    """The shooter keeps the table and the intended next ball stays live."""
    return (
        next_ball is not None and not outcome.foul and not outcome.turn_changed
        and outcome.rack_winner is None
        and not outcome.next_state.is_pocketed(next_ball)
    )


def _approach_distance(cue, ball, pocket):
    direction = ghost_ball_position(ball, pocket) - cue
    distance = float(np.linalg.norm(direction))
    # A clear segment from the wrong side of the ghost cannot pot the ball.
    if distance < 1e-7 or np.dot(direction, pocket - ball) <= 0.0:
        return np.inf
    return distance


def _next_shot_distance(state, ball_number):
    cue = state.ball_positions[0].astype(np.float64)
    ball = state.ball_positions[state.array_index_for_ball(ball_number)].astype(np.float64)
    return min((
        _approach_distance(cue, ball, POCKET_POSITIONS[pocket].astype(np.float64))
        for pocket in direct_pocket_candidates(state, ball_number)
    ), default=np.inf)


def _witnessed_position(state, direct, next_ball, *, context, simulator, rules, witnesses=None):
    target_index = state.array_index_for_ball(direct.target_ball)
    cue = state.ball_positions[0].astype(np.float64)
    ball = state.ball_positions[target_index].astype(np.float64)
    pocket = POCKET_POSITIONS[direct.target_pocket].astype(np.float64)
    if not np.isfinite(_approach_distance(cue, ball, pocket)):
        return None
    heading = reference_angle_deg(state, direct)
    best_distance = np.inf
    stop = None
    witness = None
    for action in _PROBES:
        shot = _DECODER.decode(action, heading)
        try:
            physical, outcome = simulate_nine_ball_shot(
                simulator, rules, state, context, target_ball=direct.target_ball, shot=shot,
            )
        except InvalidPhysicalTransition:
            continue
        if (
            physical.pocket_indices[target_index] != direct.target_pocket
            or not continues_to_next_ball(next_ball, outcome)
        ):
            continue
        distance = _next_shot_distance(outcome.next_state, next_ball)
        if distance < best_distance:
            best_distance = distance
            stop = tuple(float(x) for x in outcome.next_state.ball_positions[0])
            witness = shot
    if stop is None:
        return None
    goal = NineBallGoal(
        "POSITION_ATTACK", direct.target_ball, direct.target_pocket, stop, POSITION_RADIUS_M,
    )
    if witnesses is not None:
        witnesses[goal] = witness
    return goal


def generate_outcome_position_goals(state, context, simulator, rules, *, learned_safety=False, witnesses=None):
    """Offer at most one physically witnessed cue-stop goal per current pocket."""
    position_goal = partial(
        _witnessed_position, context=context, simulator=simulator, rules=rules, witnesses=witnesses,
    )
    return generate_nine_ball_goals(
        state, learned_safety=learned_safety, position_goal=position_goal,
    )


def position_goal_metrics(state, goal, physical, outcome):
    """Same exact-pot/continuation/stop contract as the Micro evaluator."""
    target_index = state.array_index_for_ball(goal.target_ball)
    next_ball = min((n for n in state.on_table_object_balls()
                     if n != goal.target_ball), default=None)
    exact = (not outcome.foul and
             int(physical.pocket_indices[target_index]) == goal.target_pocket)
    continuation = bool(exact and continues_to_next_ball(next_ball, outcome))
    distance = float(np.linalg.norm(
        np.asarray(outcome.next_state.ball_positions[0], dtype=np.float64)
        - goal.cue_stop_xy)) if continuation else None
    return {"exact_pot": bool(exact), "continuation": continuation,
            "stop_distance_m": distance,
            "success": bool(continuation and distance <= goal.cue_stop_radius)}


def execute_position_with_witness(state, goal, actor_shot, witness, simulate):
    """Prefer the actor; replay a bounded known witness only after goal failure.

    Return the actual shot and physical outcome, never combine old and new
    rewards. If replay fails, preserve the actor outcome or original error.
    """
    from src.game.nine_ball_physics_guard import (
        CueClearanceExhausted, simulate_with_cue_clearance,
    )
    actor_result, actor_error = None, None
    trials = 0
    report = {"actor_success": False, "actor_invalid": False,
              "witness_attempted": False, "witness_selected": False,
              "witness_failed": False}
    try:
        actor_result = simulate_with_cue_clearance(simulate, actor_shot)
        trials = actor_result[3]
        report["actor_success"] = position_goal_metrics(
            state, goal, actor_result[1], actor_result[2])["success"]
    except InvalidPhysicalTransition as exc:
        actor_error = exc
        report["actor_invalid"] = True
        if isinstance(exc, CueClearanceExhausted):
            trials = exc.trials
    if report["actor_success"]:
        return (*actor_result, report)
    report["witness_attempted"] = True
    try:
        physical, outcome = simulate(witness)
    except InvalidPhysicalTransition:
        report["witness_failed"] = True
    else:
        if position_goal_metrics(state, goal, physical, outcome)["success"]:
            report["witness_selected"] = True
            return witness, physical, outcome, trials, report
        report["witness_failed"] = True
    if actor_error is not None:
        raise actor_error
    return (*actor_result, report)
