"""Shared match adapters and the independent two-ply PickPocket adaptation."""

from math import dist, exp

import numpy as np
import torch

from src.common.table import POCKET_POSITIONS
from src.env.multi_ball_fastfiz import MultiBallFastFizSimulator
from src.game.agents.baselines.pickpocket.agent import (
    PhysicalErrorModel,
    _rack_fingerprint,
)
from src.game.agents.baselines.pot_only_greedy import PotOnlyGreedyAgent
from src.game.nine_ball_agents import GeometryNineBallAgent, ShotPlan
from src.game.nine_ball_encoding_v3 import (
    NineBallGoal,
    conditioned_observation_v3,
    encode_rack_v3,
    reference_angle_deg,
)
from src.game.nine_ball_physics_guard import (
    InvalidPhysicalTransition,
    simulate_nine_ball_shot,
    simulate_with_cue_clearance,
)
from src.game.nine_ball_rules import NineBallRules
from src.micro.shot_control import WPA_NINE_BALL_BREAK_DECODER, PhysicalShot5D

from .paths import Aim, Path, encode_aim, geometric_aims
from .search import decode, placement


class Controlled(GeometryNineBallAgent):
    """All comparisons use the exact same break weights, rule engine and placement."""

    cue_placement_candidates = staticmethod(placement)

    def __init__(self, breaker, max_rails, seed):
        super().__init__()
        self.breaker, self.max_rails, self.seed = breaker, max_rails, seed
        self.device = next(breaker.parameters()).device
        self.simulator = None
        self.rules = NineBallRules(wpa_break_rules=True)

    def simulate(self, s, c, g, shot):
        return simulate_nine_ball_shot(
            self.simulator, self.rules, s, c, target_ball=g.target_ball, shot=shot
        )

    def checked(self, s, c, g, shot):
        return simulate_with_cue_clearance(lambda x: self.simulate(s, c, g, x), shot)

    @torch.no_grad()
    def choose_match_shot(self, s, c, position):
        if self.simulator is None:
            self.simulator = MultiBallFastFizSimulator(s.config)
        target = min(s.on_table_object_balls())
        if c.pending_choice:
            g = NineBallGoal("ACCEPT_TABLE", target)
            return ShotPlan(target, None, g.kind, macro_goal=g)
        if s.break_shot:
            g = NineBallGoal("BREAK", target)
            obs = torch.as_tensor(
                conditioned_observation_v3(s, g, c), device=self.device
            )
            a = self.breaker.deterministic(obs[None])[0].cpu().numpy()
            shot = WPA_NINE_BALL_BREAK_DECODER.decode(a, reference_angle_deg(s, g))
            shot = self.checked(s, c, g, shot)[0]
            return ShotPlan(target, shot, "SHARED_BREAK", macro_goal=g)
        rng = np.random.default_rng(_rack_fingerprint(s, c, self.seed))
        return self.ordinary(s, c, rng)


class Greedy(Controlled):
    """Use v3 shortest clear pocket rule and precisely the evaluated v4 actor."""

    def __init__(self, net):
        super().__init__(net.breaker, 0, 0)
        self.actor = net.actor

    def ordinary(self, s, c, rng):
        old = PotOnlyGreedyAgent._choose_goal(self, s, c)
        choices = geometric_aims(s, 0)
        g = next(
            (
                g
                for g in choices
                if g.target_pocket == old.target_pocket and g.kind == "DIRECT_ATTACK"
            ),
            None,
        )
        if g is None:
            from src.env.shot_geometry import ghost_ball_position

            a = tuple(map(float, s.ball_positions[0]))
            b = s.ball_positions[s.array_index_for_ball(old.target_ball)]
            if old.target_pocket is not None:
                b = ghost_ball_position(b, POCKET_POSITIONS[old.target_pocket])
            g = Aim(
                "DIRECT_ATTACK",
                old.target_ball,
                old.target_pocket,
                path=Path((), (a, tuple(b)), reference_angle_deg(s, old), dist(a, b)),
            )
        x = np.concatenate((encode_rack_v3(s, c), encode_aim(g)))
        act = self.actor(torch.as_tensor(x[None], device=self.device))[0].cpu().numpy()
        shot = self.checked(s, c, g, decode(g, act))[0]
        return ShotPlan(g.target_ball, shot, "POT_GREEDY", g.target_pocket, g)


class PickPocket(Controlled):
    """Two-ply noisy physical sampling, turn-aware weighted top-three mobility.

    Nine-ball adaptation of Smith 2006/07. Uses an analytic difficulty proxy
    in place of the original pool-specific empirical probability tables.
    """

    def __init__(self, breaker, max_rails, seed, *, samples=8, breadth=12, replies=4):
        super().__init__(breaker, max_rails, seed)
        if min(samples, breadth, replies) < 1:
            raise ValueError("Positive PickPocket sample counts required")
        self.samples, self.breadth, self.replies = samples, breadth, replies
        self.error = PhysicalErrorModel()

    @staticmethod
    def estimate(g):
        return g.path.alignment**0.6 * exp(
            -0.24 * g.path.length - 0.35 * len(g.path.rails)
        )

    def mobility(self, s):
        # Each pocket contributes at most once.
        best = {}
        for g in geometric_aims(s, 0):
            if g.target_pocket is not None:
                best[g.target_pocket] = max(
                    best.get(g.target_pocket, 0.0), self.estimate(g)
                )
        return sum(
            w * p
            for w, p in zip((1.0, 0.33, 0.15), sorted(best.values(), reverse=True))
        )

    def continuation(self, s, r, rng, depth):
        if r.rack_winner is not None:
            return 2.0 if r.rack_winner == s.current_player else -2.0
        if r.foul:
            return -1.6
        after = r.next_state
        if depth:
            reply = self.best(after, r.next_context, rng, depth - 1)
            if reply is not None:
                return (-1 if r.turn_changed else 1) * reply[0]
        return (-1 if r.turn_changed else 1) * self.mobility(after)

    def best(self, s, c, rng, depth):
        aims = sorted(
            geometric_aims(s, self.max_rails, 1), key=self.estimate, reverse=True
        )
        limit = self.breadth if depth else self.replies
        attacks = [g for g in aims if g.target_pocket is not None]
        safeties = [g for g in aims if g.kind == "SAFETY"]
        best = None
        for defend, goals in ((False, attacks), (True, safeties)):
            if defend and best and best[1] >= 0.65:
                break
            proposals = [
                (g, speed, tip)
                for speed, tip in ((1.8, 0.0), (1.3, -3.0), (2.7, 3.0), (2.2, -2.0))
                for g in goals
            ]
            for g, speed, tip in proposals[:limit]:
                speed += min(2.0, 0.5 * len(g.path.rails))
                shot = PhysicalShot5D(
                    speed * (0.75 if defend else 1.0), g.path.heading, 6.0, 0.0, tip
                )
                try:
                    shot = self.checked(s, c, g, shot)[0]
                except InvalidPhysicalTransition:
                    continue
                values, pots = [], 0
                for _ in range(self.samples):
                    try:
                        p, r = self.simulate(s, c, g, self.error.perturb(shot, rng))
                    except InvalidPhysicalTransition:
                        continue
                    pots += int(
                        not r.foul
                        and g.target_pocket is not None
                        and p.pocket_indices[s.array_index_for_ball(g.target_ball)]
                        == g.target_pocket
                    )
                    values.append(self.continuation(s, r, rng, depth))
                if values:
                    # Separate reliability cost for missing samples. No synthetic transitions.
                    score = sum(values) / len(values) - 2 * (
                        1 - len(values) / self.samples
                    )
                    if best is None or score > best[0]:
                        best = score, pots / self.samples, g, shot
        return best

    def ordinary(self, s, c, rng):
        best = self.best(s, c, rng, 1)
        if best is None:
            g = geometric_aims(s, self.max_rails, 1)[0]
            shot = self.checked(
                s, c, g, PhysicalShot5D(2.0, g.path.heading, 10.0, 0.0, 0.0)
            )[0]
        else:
            _, _, g, shot = best
        return ShotPlan(g.target_ball, shot, "PICKPOCKET_2PLY", g.target_pocket, g)
