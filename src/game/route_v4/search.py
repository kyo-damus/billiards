"""Turn-aware PUCT. The action is a tactical intent paired with a physical path."""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import torch

from src.common.table import TABLE_LENGTH, TABLE_WIDTH
from src.game.nine_ball_agents import GeometryNineBallAgent, ShotPlan
from src.game.nine_ball_cue_placement_experiment import geometry_placement_ranking
from src.game.nine_ball_encoding_v3 import (
    TABLE_CHOICES,
    conditioned_observation_v3,
    encode_macro_state,
    encode_rack_v3,
    generate_nine_ball_goals,
    reference_angle_deg,
    rule_goals,
)
from src.game.nine_ball_mcts_v3 import NineBallMCTS, SearchEdge
from src.game.nine_ball_physics_guard import (
    InvalidPhysicalTransition,
    simulate_nine_ball_shot,
    validate_rack_layout,
)
from src.game.nine_ball_position import _next_shot_distance, continues_to_next_ball
from src.game.nine_ball_rules import NineBallRules
from src.micro.shot_control import WPA_NINE_BALL_BREAK_DECODER, Shot5DDecoder

from .models import VERSION
from .outcomes import invalid, label
from .paths import MAX_RAILS, encode_aim, geometric_aims, matched

DIRECT = Shot5DDecoder()
KICK = Shot5DDecoder(max_speed=5.5)


@dataclass(frozen=True)
class SearchConfig:
    max_rails: int = 3
    per_depth: int = 2
    simulations: int = 128
    depth: int = 3
    probes: int = 9
    guard: bool = True
    assist: bool = False
    uniform: bool = False
    explore: int = 0

    def __post_init__(self):
        if (
            not 0 <= self.max_rails <= MAX_RAILS
            or self.probes < 0
            or self.explore < 0
            or min(self.per_depth, self.simulations, self.depth) < 1
        ):
            raise ValueError("Bad route/search budget")


def placement(state):
    default = GeometryNineBallAgent().cue_placement_candidates(state)
    ranked = tuple(tuple(r["xy"]) for r in geometry_placement_ranking(state, default))
    return ranked + tuple(p for p in default if p not in set(ranked))


def decode(goal, action):
    return (KICK if goal.path.rails else DIRECT).decode(action, goal.path.heading)


def probe_action(goal, i):
    # Low-discrepancy offsets include exact ghost line, wider offsets on long kicks.
    angle = (
        (0.0, -0.08, 0.08, -0.2, 0.2, -0.4, 0.4, -0.6, 0.6)[i % 9]
        if goal.path.rails
        else 0.0
    )
    speed = (0.05, -0.45, 0.55)[(i // 3) % 3]
    return np.array(
        [speed, angle, -0.8, 0.0, (0.0, -0.4, 0.4)[i % 3]], dtype=np.float32
    )


def position(state, context, goal, simulator, rules, count):
    others = sorted(state.on_table_object_balls())[1:]
    if not others:
        return None, None
    best, score = None, float("inf")
    for i in range(count):
        a = probe_action(goal, i)
        try:
            p, r = simulate_nine_ball_shot(
                simulator,
                rules,
                state,
                context,
                target_ball=goal.target_ball,
                shot=decode(goal, a),
            )
        except InvalidPhysicalTransition:
            continue
        if (
            not matched(goal, p)
            or not continues_to_next_ball(others[0], r)
            or p.pocket_indices[state.array_index_for_ball(goal.target_ball)]
            != goal.target_pocket
        ):
            continue
        distance = _next_shot_distance(r.next_state, others[0])
        if distance < score:
            score = distance
            best = tuple(map(float, r.next_state.ball_positions[0])), a
    if best:
        xy, action = best
    else:
        # Still offer a geometric leave on a kick with no known witness.
        # Aim behind the next object on a line towards a clear pocket.
        from src.common.table import POCKET_POSITIONS

        from .paths import _space

        pos = state.ball_positions[state.array_index_for_ball(others[0])].astype(float)
        obs = [state.ball_positions[state.array_index_for_ball(n)] for n in others[1:]]
        options = []
        for hole in POCKET_POSITIONS.values():
            v = pos - hole
            length = float(np.linalg.norm(v))
            point = pos + 0.28 * v / max(length, 1.0e-8)
            if (
                0.06 < point[0] < TABLE_WIDTH - 0.06
                and 0.06 < point[1] < TABLE_LENGTH - 0.06
                and _space(point, hole, obs) >= 0
            ):
                options.append((length, tuple(map(float, point))))
        if not options:
            return None, None
        xy, action = min(options)[1], None
    return replace(
        goal, kind="POSITION_ATTACK", cue_stop_xy=xy, cue_stop_radius=0.10
    ), action


def group_counts(goals):
    keys = [(g.kind, g.target_pocket) for g in goals]
    counts = Counter(keys)
    return [counts[k] for k in keys]


def teacher(root):
    """Keep raw visits for auditing. Condition policy targets on the same guard as play."""
    visits = np.asarray(root["root_visits"], dtype=np.int64)
    i = root["chosen_index"]
    if visits.sum() != root["simulations"] or (visits < 0).any():
        raise ValueError("Corrupted visit metadata")
    allowed = np.array([r is None for r in root["root_invalid_reasons"]])
    if root["root_foul_guard_applied"]:
        if not root["root_foul_guard"]:
            raise ValueError("Guard provenance missing")
        allowed &= np.asarray([f is False for f in root["root_observed_foul"]])
    votes = visits * allowed
    if not allowed[i] or votes[i] <= 0 or votes[i] != votes.max():
        raise ValueError("Guarded decision not consistent with surviving visits")
    return (votes / votes.sum()).tolist()


def measured(state, goal, p, r, collect):
    data = label(state, goal, p, r)
    if collect and data["route"] and data["exact"]:
        following = min(
            (n for n in state.on_table_object_balls() if n != goal.target_ball),
            default=None,
        )
        if continues_to_next_ball(following, r):
            data["achieved_stop"] = list(map(float, r.next_state.ball_positions[0]))
    return data


class RouteTree(NineBallMCTS):
    def __init__(self, agent, config, layout_split):
        self.config = config
        self.net = agent.net
        self.refine = bool(config.explore and hasattr(self.net.actor, "propose"))
        super().__init__(
            agent,
            value_network=None if config.uniform else self.net.macro.value,
            simulations=config.simulations,
            max_depth=config.depth,
            root_foul_guard=config.guard,
            learned_break=True,
            learned_safety=True,
            outcome_position=True,
            position_witness_fallback=config.assist,
            rules=NineBallRules(wpa_break_rules=True),
            gamma=1.0,
            match_aware=True,
            layout_split=layout_split,
        )
        if not hasattr(self.simulator.native, "get_last_rail_ids"):
            raise RuntimeError("Rebuild FastFiz for route verification")

    @torch.no_grad()
    def _expand(self, node):
        if node.expanded or node.winner is not None:
            return
        self._prepare(node)
        s, c = node.state, node.context
        validate_rack_layout(s)
        demos, goals = {}, []
        if s.break_shot:
            goals.extend(generate_nine_ball_goals(s, learned_break=True))
        elif not c.pending_choice:
            for g in geometric_aims(s, self.config.max_rails, self.config.per_depth):
                goals.append(g)
                if g.kind == "DIRECT_ATTACK":
                    pos, a = position(
                        s, c, g, self.simulator, self.rules, self.config.probes
                    )
                    if pos:
                        goals.append(pos)
                        if a is not None:
                            demos[pos] = a
        goals.extend(rule_goals(s, c))
        counts = group_counts(goals)
        if self.config.uniform:
            priors = np.full(len(goals), 1.0 / len(goals))
        else:
            x = torch.as_tensor(
                encode_macro_state(s, c, node.match_position), device=self.device
            )
            y = torch.as_tensor(
                np.stack([encode_aim(g) for g in goals]), device=self.device
            )
            logits, _, _, _ = self.net.macro(x[None], y[None], x.new_tensor([counts]))
            priors = logits[0].softmax(0).cpu().numpy()
        node.edges = []
        for g, p in zip(goals, priors):
            e = SearchEdge(g, float(p))
            e.demo = demos.get(g)
            if self.config.assist and e.demo is not None:
                e.position_witness = decode(g, e.demo)
            e.micro_rows, e.observation = [], None
            node.edges.append(e)
        # One batched actor call per node. Each cached action belongs to one edge.
        ordinary = [e for e in node.edges if getattr(e.goal, "path", None) is not None]
        if ordinary:
            obs = self.observations(s, c, ordinary)
            for edge, act in zip(ordinary, self.net.actor(obs).cpu().numpy()):
                edge.raw_action = act
        node.expanded = True

    def observations(self, state, context, edges):
        x = encode_rack_v3(state, context)
        return torch.as_tensor(
            np.stack([np.concatenate([x, encode_aim(e.goal)]) for e in edges]),
            device=self.device,
        )

    def _plan_edge(self, node, edge):
        if getattr(edge.goal, "path", None) is None:
            return super()._plan_edge(node, edge)
        g = edge.goal
        return ShotPlan(
            g.target_ball,
            decode(g, edge.raw_action),
            g.kind + "_ROUTE4",
            g.target_pocket,
            g,
        )

    def _execute_edge(self, node, edge, plan, simulate):
        g = edge.goal
        if getattr(g, "path", None) is None:
            return super()._execute_edge(node, edge, plan, simulate)
        # One unmodified actor trial before any clearance/witness substitution.
        action = edge.raw_action.tolist()

        def record(shot):
            first = not edge.micro_rows
            try:
                p, r = simulate(shot=shot)
            except InvalidPhysicalTransition:
                if first:
                    edge.micro_rows.append(
                        dict(source="actor", action=action, **invalid())
                    )
                raise
            if first:
                edge.micro_rows.append(
                    dict(
                        source="actor",
                        action=action,
                        **measured(node.state, g, p, r, self.refine),
                    )
                )
            return p, r

        shot, p, r, trials = super()._execute_edge(node, edge, plan, record)
        source = (
            "witness"
            if (edge.position_execution or {}).get("witness_selected")
            else "clearance"
            if shot != plan.shot
            else "actor"
        )
        edge.observation = dict(source=source, **label(node.state, g, p, r))
        return shot, p, r, trials

    def _probe(self, edge, state, context, a, source):
        g = edge.goal
        try:
            p, r = simulate_nine_ball_shot(
                self.simulator,
                self.rules,
                state,
                context,
                target_ball=g.target_ball,
                shot=decode(g, a),
            )
            y = measured(state, g, p, r, self.refine)
        except InvalidPhysicalTransition:
            y = invalid()
        edge.micro_rows.append(dict(source=source, action=a.tolist(), **y))

    def _compare(self, edges, state, context):
        # Runs AFTER search. Never insert a new played edge or change a visit.
        if not edges:
            return
        obs = self.observations(state, context, edges)
        bank = self.net.actor.propose(obs).cpu().numpy()
        rng = self.micro_agent.rng
        for e, proposals in zip(edges, bank):
            seen = {tuple(e.micro_rows[0]["action"])}

            def trial(a, source="exploration", e=e, seen=seen):
                a = np.asarray(a, dtype=np.float32)
                if tuple(a) not in seen:
                    self._probe(e, state, context, a, source)
                    seen.add(tuple(a))

            if e.demo is not None:
                trial(e.demo, "verified_probe")
            for action in proposals:
                trial(action, "policy_sample")
            for j in range(self.config.explore):
                if j % 3 == 0:
                    trial(probe_action(e.goal, int(rng.integers(9))))
                    continue
                best = max(
                    e.micro_rows,
                    key=lambda t: (
                        t["aux"][0],
                        -t["aux"][1],
                        t["aux"][2],
                        t["aux"][6],
                        t["reward"] if t["reward"] is not None else -np.inf,
                    ),
                )
                scale = (
                    [0.12, 0.035, 0.11, 0.12, 0.12]
                    if j % 3 == 1
                    else [0.035, 0.006, 0.025, 0.03, 0.03]
                )
                trial(np.clip(best["action"] + rng.normal(0, scale), -1, 1))

    @torch.no_grad()
    def search(self, state, context, match_position):
        choice = super().search(state, context, match_position)
        root, report = self.last_root, self.last_report
        # Extra off-policy action exploration is training only. It cannot alter visits or play.
        if self.refine:
            self._compare([e for e in root.edges if e.micro_rows], state, context)
            report["comparison_trials"] = True
        elif self.config.explore:
            rng = self.micro_agent.rng
            visited = [e for e in root.edges if e.micro_rows]
            samples = []
            if visited:
                obs = self.observations(state, context, visited)
                draws = (self.config.explore + 2) // 3
                samples = (
                    self.net.actor(obs.repeat_interleave(draws, 0), sample=True)[0]
                    .reshape(len(visited), draws, 5)
                    .cpu()
                    .numpy()
                )
            for e, draws in zip(visited, samples):
                if e.demo is not None:
                    self._probe(e, state, context, e.demo, "verified_probe")
                for j in range(self.config.explore):
                    if j % 3 == 0:
                        self._probe(e, state, context, draws[j // 3], "policy_sample")
                        continue
                    if j % 3 == 1:
                        a = probe_action(e.goal, int(rng.integers(9)))
                    else:
                        a = np.asarray(e.micro_rows[0]["action"])
                        a = np.clip(
                            a + rng.normal(0, [0.12, 0.035, 0.11, 0.12, 0.12]), -1, 1
                        ).astype(np.float32)
                    self._probe(e, state, context, a, "exploration")
        report.update(
            route_version=VERSION,
            policy_target=teacher(report),
            groups=group_counts([e.goal for e in root.edges]),
            actions=[
                dict(
                    features=encode_aim(e.goal).tolist(),
                    kind=e.goal.kind,
                    rails=getattr(getattr(e.goal, "path", None), "rails", ()),
                    outcome=e.observation,
                    trials=e.micro_rows,
                )
                for e in root.edges
            ],
        )
        return choice


class RouteAgent(GeometryNineBallAgent):
    cue_placement_candidates = staticmethod(placement)

    def __init__(self, net, config, split, seed=0):
        super().__init__()
        self.net = net.eval()
        self.device = next(net.parameters()).device
        self.rng = np.random.default_rng(seed)
        self.tree = RouteTree(self, config, split)

    @torch.no_grad()
    def plan_goal(self, state, goal, context):
        if goal.kind in TABLE_CHOICES or goal.explicit_shot is not None:
            shot = goal.explicit_shot
        elif goal.kind == "BREAK":
            obs = torch.as_tensor(
                conditioned_observation_v3(state, goal, context), device=self.device
            )
            action = self.net.breaker.deterministic(obs[None])[0].cpu().numpy()
            shot = WPA_NINE_BALL_BREAK_DECODER.decode(
                action, reference_angle_deg(state, goal)
            )
        else:
            obs = np.concatenate([encode_rack_v3(state, context), encode_aim(goal)])
            action = (
                self.net.actor(torch.as_tensor(obs[None], device=self.device))[0]
                .cpu()
                .numpy()
            )
            shot = decode(goal, action)
        return ShotPlan(
            goal.target_ball, shot, goal.kind + "_ROUTE4", goal.target_pocket, goal
        )

    def choose_match_shot(self, state, context, match_position):
        self.tree.search(state, context, match_position)
        return replace(self.tree.last_plan, macro_search=self.tree.last_report)
