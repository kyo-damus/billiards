"""Fixed dev states. Measure both actors and raw Macro ranking without execution guards."""

from collections import Counter, defaultdict

import numpy as np
import torch

from src.env.multi_ball_fastfiz import MultiBallFastFizSimulator
from src.game.match import MatchPosition
from src.game.nine_ball_encoding_v3 import encode_macro_state
from src.game.nine_ball_physics_guard import (
    CUE_STICK_COLLISION,
    InvalidPhysicalTransition,
    NativeShotRejected,
    simulate_nine_ball_shot,
)
from src.game.nine_ball_rules import NineBallContext, NineBallRules
from src.game.nine_ball_session import RackState, TableGameConfig

from .experiment import game_at
from .opponents import Greedy
from .outcomes import invalid, label
from .paths import encode_aim, geometric_aims
from .search import decode, group_counts, position


def cases(args, folder, net, split, *, per_game=None):
    """Greedy play with initial weights on development layouts only. Never goes into replay."""
    if not args.audit_boards:
        return []
    agent = Greedy(net.eval())
    config = TableGameConfig.nine_ball_inventory()
    sim, rules = MultiBallFastFizSimulator(config), NineBallRules(wpa_break_rules=True)
    out, seen = [], set()
    for i in range(args.audit_boards):
        seed = 5100000 + i * 2 * args.race_to
        game = game_at(
            folder / f"dev_{seed}.json.gz",
            (agent, agent),
            seed,
            i % 2,
            args,
            split,
            True,
        )
        before = len(out)
        for row in game["trajectory"]:
            raw = row["state"]
            if raw["break_shot"] or "physical" not in row:
                continue
            xy = np.asarray(raw["positions"], dtype=np.float32)
            pockets = np.asarray(raw["pocket_indices"], dtype=np.int32)
            key = (xy.tobytes(), pockets.tobytes())
            if key in seen:
                continue
            seen.add(key)
            s = RackState(
                config=config,
                ball_positions=xy,
                ball_pocket_indices=pockets,
                current_player=row["player"],
                score=np.zeros(2, dtype=np.float32),
                turn_index=raw["turn_index"],
                ball_in_hand=False,
                break_shot=False,
            )
            c = NineBallContext(**row["rule_context"])
            goals = []
            for g in geometric_aims(s, args.max_rails, args.per_depth):
                goals.append(g)
                if g.kind == "DIRECT_ATTACK":
                    pos, _ = position(s, c, g, sim, rules, args.probes)
                    if pos:
                        goals.append(pos)
            out.append((s, c, MatchPosition(**row["match_context"]), goals))
            if len(out) >= args.audit_boards:
                return out
            if per_game and len(out) - before >= per_game:
                break
    return out


@torch.no_grad()
def audit(net, dev):
    if not dev:
        return {}
    sim = MultiBallFastFizSimulator(dev[0][0].config)
    rules = NineBallRules(wpa_break_rules=True)
    net.eval()
    device = next(net.parameters()).device

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    counts = defaultdict(Counter)
    for s, c, pos, goals in dev:
        x = tensor(encode_macro_state(s, c, pos))
        y = tensor(np.stack([encode_aim(g) for g in goals]))
        logits, _, _, risk = net.macro(x[None], y[None], tensor([group_counts(goals)]))
        top = int(logits.argmax())
        pred = risk[0].sigmoid().cpu().numpy()
        obs = torch.cat((x[None, :72].expand(len(goals), -1), y), dim=-1)
        if hasattr(net.actor, "select") and bool(net.actor.ready):
            actions, modes, confidence = (
                v.cpu().numpy() for v in net.actor.select(obs)
            )
        else:
            actions = net.actor(obs).cpu().numpy()
            modes = confidence = None
        for j, (g, a) in enumerate(zip(goals, actions)):
            obstructed = False
            try:
                p, r = simulate_nine_ball_shot(
                    sim, rules, s, c, target_ball=g.target_ball, shot=decode(g, a)
                )
                data = label(s, g, p, r)
            except InvalidPhysicalTransition as error:
                obstructed = isinstance(error, NativeShotRejected) and bool(
                    error.precondition & CUE_STICK_COLLISION
                )
                data = invalid()
            for k in (
                "all",
                f"{g.kind}/{len(g.path.rails)}",
                *(["macro_top"] if j == top else []),
            ):
                m = counts[k]
                m["attempted"] += 1
                m["cue_obstructions"] += int(obstructed)
                if modes is not None:
                    m[f"mode_{modes[j]}"] += 1
                    m["selector_squared_error"] += float(
                        (confidence[j] - int(data["reward"] is not None)) ** 2
                    )
                m["feasibility_squared_error"] += float(
                    (pred[j, 0] - int(data["reward"] is not None)) ** 2
                )
                if data["reward"] is None:
                    m["unexecutable"] += 1
                    continue
                m["executed"] += 1
                m["fouls"] += int(r.foul)
                m["foul_squared_error"] += float((pred[j, 1] - int(r.foul)) ** 2)
                m["exact_target_pot"] += int(data["exact"])
                m["matched"] += int(data["route"])
                m["success"] += int(data["success"])
                m["matched_success"] += int(data["route"] and data["success"])
    for m in counts.values():
        if "selector_squared_error" in m:
            m["selector_brier"] = m["selector_squared_error"] / m["attempted"]
        m["feasibility_brier"] = m["feasibility_squared_error"] / m["attempted"]
        m["foul_brier"] = (
            m["foul_squared_error"] / m["executed"] if m["executed"] else None
        )
        m["foul_rate_executed"] = m["fouls"] / m["executed"] if m["executed"] else None
        m["route_match_rate"] = m["matched"] / m["attempted"]
        m["matched_goal_rate"] = m["matched_success"] / m["attempted"]
        m["goal_rate"] = m["success"] / m["attempted"]
        m["unexecutable_rate"] = m["unexecutable"] / m["attempted"]
    return dict(boards=len(dev), metrics=dict(counts))
