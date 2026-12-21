"""Cue paths are hypotheses. Only measured FastFiz events verify a kick."""

from dataclasses import dataclass, replace
from math import atan2, cos, degrees, hypot, radians, sin

import numpy as np

from src.common.table import POCKET_POSITIONS
from src.common.table import TABLE_LENGTH as L
from src.common.table import TABLE_WIDTH as W
from src.env.shot_geometry import BALL_DIAMETER as D
from src.env.shot_geometry import BALL_RADIUS as R
from src.env.shot_geometry import ghost_ball_position
from src.game.nine_ball_encoding_v3 import NineBallGoal, encode_goal_v3

MAX_RAILS = 6
NAMES = ("SW", "NW", "N", "NE", "SE", "S")
ACTION_DIM = 36 + 6 + MAX_RAILS * 8


@dataclass(frozen=True)
class Path:
    rails: tuple
    points: tuple  # start, ordered bounce points, ghost (or ball centre)
    heading: float
    length: float
    alignment: float = 1.0
    clearance: float = 1.0


@dataclass(frozen=True)
class Aim(NineBallGoal):
    path: Path | None = None


def rail_prefix(events):
    """Ordered cue rails strictly before first cue/object contact (also on misses)."""

    def field(e, key):
        return e.get(key) if isinstance(e, dict) else getattr(e, key, None)

    t = min(
        (
            field(e, "time_s")
            for e in events
            if field(e, "kind") == "BALL_COLLISION"
            and 0 in (field(e, "ball1"), field(e, "ball2"))
        ),
        default=float("inf"),
    )
    rails = tuple(
        field(e, "rail")
        for e in sorted(events, key=lambda v: field(v, "time_s"))
        if field(e, "kind") == "RAIL_COLLISION"
        and field(e, "ball1") == 0
        and field(e, "time_s") < t
    )
    if any(r not in NAMES for r in rails):
        raise RuntimeError("Missing cushion ID. Rebuild the Phase43 FastFiz extension")
    return rails


def matched(goal, physical):
    return (
        physical.first_contact_ball == goal.target_ball
        and rail_prefix(physical.events) == goal.path.rails
    )


def encode_aim(goal):
    x = np.zeros(ACTION_DIM, np.float32)
    x[:36] = encode_goal_v3(goal)
    path = getattr(goal, "path", None)
    if path is not None:
        a = radians(path.heading)
        x[36:42] = (
            1.0,
            sin(a),
            cos(a),
            path.length / L,
            path.alignment,
            min(path.clearance, 0.3) / 0.3,
        )
        for i, rail in enumerate(path.rails):
            offset = 42 + 8 * i
            x[offset + NAMES.index(rail)] = 1.0
            u, v = path.points[i + 1]
            x[offset + 6 : offset + 8] = u / W, v / L
    return x


def _fold(x, size):
    return size - abs(x % (2 * size) - size) + R


def _segment(x, y, vertical):
    # Avoid corner jaws, middle-pocket openings and simultaneous double hits.
    if vertical:
        if min(y, L - y) < 0.09 or abs(y - L / 2) < 0.065:
            return None
        return ("S" if y < L / 2 else "N") + ("W" if x < W / 2 else "E")
    return None if min(x, W - x) < 0.09 else ("S" if y < L / 2 else "N")


def paths(start, end, max_rails):
    """Enumerate unfolded image tiles, O(k^2) images, without assuming rail order."""
    if not 0 <= max_rails <= MAX_RAILS:
        raise ValueError(f"max_rails must be 0..{MAX_RAILS}")
    start, end = tuple(map(float, start)), tuple(map(float, end))
    sizes = W - D, L - D
    if not all(R <= p[i] <= sizes[i] + R for p in (start, end) for i in (0, 1)):
        return
    origin = start[0] - R, start[1] - R
    for depth in range(max_rails + 1):
        for ix in range(-depth, depth + 1):
            n = depth - abs(ix)
            for iy in (-n, n) if n else (0,):
                tiles = ix, iy
                delta, hits = [], []
                for a, tile in enumerate(tiles):
                    size, b = sizes[a], end[a] - R
                    dx = tile * size + (size - b if tile % 2 else b) - origin[a]
                    delta.append(dx)
                    if tile and abs(dx) > 1e-10:
                        for j in range(abs(tile)):
                            hits.append(
                                (
                                    ((j + 1 if tile > 0 else -j) * size - origin[a])
                                    / dx,
                                    a,
                                )
                            )
                if len(hits) != depth or hypot(*delta) < 1e-7:
                    continue
                points, names = [start], []
                for t, axis in sorted(hits):
                    p = tuple(_fold(origin[i] + t * delta[i], sizes[i]) for i in (0, 1))
                    name = _segment(*p, axis == 0)
                    if name is None or not 1e-7 < t < 1.0 - 1e-7:
                        break
                    names.append(name)
                    points.append(p)
                else:
                    yield Path(
                        tuple(names),
                        tuple(points + [end]),
                        degrees(atan2(delta[1], delta[0])),
                        hypot(*delta),
                    )


def _space(a, b, obstacles):
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = max(dx * dx + dy * dy, 1.0e-16)
    result = 1.0
    for x, y in obstacles:
        t = min(1.0, max(0.0, ((x - a[0]) * dx + (y - a[1]) * dy) / d))
        result = min(result, hypot(x - a[0] - t * dx, y - a[1] - t * dy) - D)
    return result


def _rank(p):
    return (p.length / (p.alignment + 0.15) - min(p.clearance, 0.1), p.rails)


def geometric_aims(state, max_rails=3, per_depth=2):
    """Prune per pocket *and* reflection count. A blocked straight line cannot hide kicks."""
    if state.break_shot or state.ball_in_hand or per_depth < 1:
        raise ValueError("Need a placed, non-break state and positive route budget")
    balls = sorted(state.on_table_object_balls())
    target = balls[0]

    def xy(n):
        return tuple(map(float, state.ball_positions[state.array_index_for_ball(n)]))

    cue, ball = xy(0), xy(target)
    others = [xy(n) for n in balls[1:]]
    result = []
    for pocket in (*range(6), None):
        if pocket is None:
            dest = ball
        else:
            hole = tuple(map(float, POCKET_POSITIONS[pocket]))
            if (
                _space(ball, hole, others) < 0.0
                or hypot(hole[0] - ball[0], hole[1] - ball[1]) < 1e-7
            ):
                continue
            dest = ghost_ball_position(np.array(ball), np.array(hole))
        buckets = {}
        for path in paths(cue, dest, max_rails):
            src = path.points[-2]
            align = 1.0
            if pocket is not None:
                dx, dy = dest[0] - src[0], dest[1] - src[1]
                align = float(
                    (dx * (ball[0] - dest[0]) + dy * (ball[1] - dest[1]))
                    / (max(hypot(dx, dy), 1e-8) * D)
                )
                if align <= 0.01:
                    continue
            clear = min(
                _space(a, b, others + ([ball] if i < len(path.rails) else []))
                for i, (a, b) in enumerate(zip(path.points, path.points[1:]))
            )
            if clear >= -1e-6:
                buckets.setdefault(len(path.rails), []).append(
                    replace(path, alignment=align, clearance=clear)
                )
        for group in buckets.values():
            for path in sorted(group, key=_rank)[:per_depth]:
                result.append(
                    Aim(
                        "SAFETY" if pocket is None else "DIRECT_ATTACK",
                        target,
                        pocket,
                        path=path,
                    )
                )
    if not result:
        # Preserve a real shot attempt even in a completely snookered position.
        angle = degrees(atan2(ball[1] - cue[1], ball[0] - cue[0]))
        result.append(
            Aim(
                "SAFETY",
                target,
                path=Path(
                    (),
                    (cue, ball),
                    angle,
                    hypot(ball[0] - cue[0], ball[1] - cue[1]),
                    clearance=0.0,
                ),
            )
        )
    return result
