"""Physical targets. An invalid request has NO game reward or foul label."""

from math import dist, exp

from src.game.nine_ball_position import position_goal_metrics

from .paths import geometric_aims, matched, rail_prefix


def label(state, goal, physical, result):
    reasons = result.foul_reasons
    legal = not result.foul
    follows = matched(goal, physical)
    exact = bool(
        legal
        and goal.target_pocket is not None
        and physical.pocket_indices[state.array_index_for_ball(goal.target_ball)]
        == goal.target_pocket
    )
    won = result.rack_winner == state.current_player
    success, reward = exact, 0.0
    if not legal:
        reward = (
            -1.5
            - 0.3 * ("cue_scratch" in reasons)
            - 0.2 * (physical.first_contact_ball != goal.target_ball)
        )
    elif won:
        # Winning is valuable even if the requested goal was missed (e.g. an incidental 9).
        reward = 3.0
        success = exact and goal.kind == "DIRECT_ATTACK"
    elif goal.kind == "SAFETY":
        after = result.next_state
        target = min(after.on_table_object_balls())
        options = sum(g.target_pocket is not None for g in geometric_aims(after, 0))
        separation = dist(
            after.ball_positions[0],
            after.ball_positions[after.array_index_for_ball(target)],
        )
        success = result.turn_changed and options == 0
        reward = (
            0.3 + 0.15 * min(separation, 2.0) - 0.14 * options + 0.8 * success
            if result.turn_changed
            else -0.3
        )
    else:
        reward = 1.55 if exact else (0.25 if result.newly_pocketed else -0.15)
        if goal.kind == "POSITION_ATTACK":
            metrics = position_goal_metrics(state, goal, physical, result)
            success = metrics["success"]
            if metrics["continuation"]:
                reward += (
                    0.7 * exp(-metrics["stop_distance_m"] / (2 * goal.cue_stop_radius))
                    + 0.55 * success
                )
    if legal:
        reward += 0.25 if follows else -0.25
    return dict(
        reward=float(reward),
        actual=list(rail_prefix(physical.events)),
        exact=exact,
        success=bool(success),
        route=bool(follows),
        aux=list(
            map(
                int,
                [
                    True,
                    result.foul,
                    follows,
                    "cue_scratch" in reasons,
                    physical.first_contact_ball != goal.target_ball,
                    "no_rail_after_contact" in reasons,
                    success,
                ],
            )
        ),
    )


def invalid():
    return dict(reward=None, aux=[0] + [-1] * 6)
