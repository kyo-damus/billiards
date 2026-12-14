"""Actor-first bounded WPA break recovery, without modifying learned weights."""

from src.game.nine_ball_encoding_v3 import reference_angle_deg
from src.game.nine_ball_physics_guard import (
    CueClearanceExhausted, InvalidPhysicalTransition, simulate_with_cue_clearance,
)
from src.micro.shot_control import WPA_NINE_BALL_BREAK_DECODER

# 45 deterministic candidates within the existing WPA decoder. Prefer higher
# speeds and near-center aim. This is a development grid, not a learned policy.
BREAK_ACTIONS = tuple(
    (speed, aim, -0.6, 0.0, tip)
    for speed in (1.0, 0.65, 0.0)
    for aim in (0.0, -0.25, 0.25, -0.5, 0.5)
    for tip in (0.0, -0.5, 0.5)
)


def break_outcome(outcome):
    if outcome.foul:
        return "foul"
    if outcome.illegal_break:
        return "three_ball_short"
    return "legal_with_pot" if outcome.newly_pocketed else "legal_without_pot"


def execute_break_with_recovery(state, goal, actor_shot, simulate):
    """Keep an already legal actor break. Otherwise try <=45 explicit shots.

    Only adopt a physically verified legal break. Prefer rack win, then
    number of balls pocketed, then deterministic proposal order. Keep the
    original executable shot if no legal candidate exists; never invent an
    outcome or swallow an unrelated simulator error.
    """
    report = {"actor_outcome": "physics_rejected", "attempted": False,
              "selected": False, "probes": 0, "invalid": 0,
              "legal_candidates": 0, "selected_outcome": None}
    actor_result, actor_error = None, None
    trials = 0
    try:
        actor_result = simulate_with_cue_clearance(simulate, actor_shot)
        trials = actor_result[3]
        report["actor_outcome"] = break_outcome(actor_result[2])
    except InvalidPhysicalTransition as exc:
        actor_error = exc
        if isinstance(exc, CueClearanceExhausted):
            trials = exc.trials
    if report["actor_outcome"].startswith("legal_"):
        report["selected_outcome"] = report["actor_outcome"]
        return (*actor_result, report)

    report["attempted"] = True
    heading = reference_angle_deg(state, goal)
    seen = {actor_shot}
    if actor_result is not None:
        seen.add(actor_result[0])
    best = None
    best_rank = None
    for action in BREAK_ACTIONS:
        shot = WPA_NINE_BALL_BREAK_DECODER.decode(action, heading)
        if shot in seen:
            continue
        seen.add(shot)
        report["probes"] += 1
        try:
            physical, outcome = simulate(shot)
        except InvalidPhysicalTransition:
            report["invalid"] += 1
            continue
        if not break_outcome(outcome).startswith("legal_"):
            continue
        report["legal_candidates"] += 1
        rank = (outcome.rack_winner == state.current_player,
                len(outcome.newly_pocketed))
        if best is None or rank > best_rank:
            best, best_rank = (shot, physical, outcome, trials), rank
    if best is not None:
        report["selected"] = True
        report["selected_outcome"] = break_outcome(best[2])
        return (*best, report)
    if actor_error is not None:
        raise actor_error
    report["selected_outcome"] = report["actor_outcome"]
    return (*actor_result, report)
