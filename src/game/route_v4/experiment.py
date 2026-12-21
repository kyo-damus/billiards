"""Paired nine-ball experiment I/O, replay validation and match-level diagnostics."""

import gzip
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from scripts.collect_nine_ball_self_play import play_match
from src.env.multi_ball_fastfiz import PHYSICS_COUNTER, MultiBallFastFizSimulator
from src.game.match import MatchConfig
from src.game.nine_ball_rack_split import load_rack_layout_split
from src.game.nine_ball_session import NineBallMatchSession

from .paths import rail_prefix


@contextmanager
def new_file(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def digest(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
        return h.hexdigest()


def partition(path, split):
    source = load_rack_layout_split(path)
    if len(source.evaluation) < 2:
        raise ValueError("Need at least two reserved layouts")
    orders = sorted(
        source.evaluation, key=lambda x: hashlib.sha256(b"route-v4" + bytes(x)).digest()
    )
    cut = max(1, len(orders) // 4)
    return replace(
        source, evaluation=tuple(orders[:cut] if split == "dev" else orders[cut:])
    )


class Meter:
    def __init__(self, agent):
        self.agent = agent
        self.cue_placement_candidates = agent.cue_placement_candidates
        self.totals = Counter()

    def choose_match_shot(self, *args):
        counter = [0]
        token = PHYSICS_COUNTER.set(counter)
        start = perf_counter()
        try:
            return self.agent.choose_match_shot(*args)
        finally:
            self.totals.update(
                dict(seconds=perf_counter() - start, physics=counter[0], decisions=1)
            )
            PHYSICS_COUNTER.reset(token)


def game_at(path, agents, seed, first, args, split, evaluation):
    identity = dict(
        seed=seed,
        race_to=args.race_to,
        break_policy="alternate",
        first_breaker=first,
        evaluation=evaluation,
    )
    if path.is_file():
        with gzip.open(path, "rt") as f:
            cached = json.load(f)
        if any(cached[k] != v for k, v in identity.items()):
            raise ValueError("Cached game identity mismatch")
        return cached
    if agents is None:
        raise FileNotFoundError(path)
    match = NineBallMatchSession(
        simulator_factory=MultiBallFastFizSimulator,
        match_config=MatchConfig(args.race_to, "nine_ball", first, "alternate"),
        seed=seed,
        wpa_break_rules=True,
        layout_split=split,
        evaluation=evaluation,
    )
    meters = tuple(Meter(a) for a in agents)
    game = play_match(match, meters, max_shots_per_rack=args.max_shots)
    game.update(**identity, compute=[m.totals for m in meters])
    with new_file(path) as tmp:
        with gzip.open(tmp, "wt", compresslevel=2) as f:
            json.dump(game, f, allow_nan=False, separators=(",", ":"))
    print(
        f"{path.parent.name}/{path.name} {game['stop_reason']} shots={game['shots']} "
        f"score={game['rack_wins']}",
        flush=True,
    )
    return game


def stats(game, player):
    m = Counter(game["compute"][player])
    running = False
    for row in game["trajectory"]:
        if row["player"] != player or "physical" not in row:
            running = False
            continue
        act, r = row["chosen_action"], row["rule_result"]
        phys = row["physical"]
        m["shots"] += 1
        m["fouls"] += int(r["foul"])
        m["illegal_breaks"] += int(r["illegal_break"])
        m["scratches"] += int("cue_scratch" in r["foul_reasons"])
        if row["state"]["break_shot"]:
            m["breaks"] += 1
            running = not r["turn_changed"] and not r["foul"]
            continue
        if running and r["rack_winner"] == player:
            m["break_and_runs"] += 1
        running = running and not r["turn_changed"] and r["rack_winner"] is None
        m["legal_target_pots"] += int(
            not r["foul"] and act["target_ball"] in r["newly_pocketed"]
        )
        m["regular_shots"] += 1
        rails = rail_prefix(phys["events"])
        m[f"observed_rails_{len(rails)}"] += 1
        root = act.get("macro_search") or {}
        if not root.get("route_version"):
            continue
        a = root["actions"][root["chosen_index"]]
        out = a["outcome"]
        if not out:
            continue
        if tuple(out["actual"]) != rails or out["aux"][1] != int(r["foul"]):
            raise RuntimeError("Live execution diverged from search")
        m["source_" + out["source"]] += 1
        m["route_matches"] += int(out["route"])
        m["guard_changed_max"] += int(
            root["root_visits"][root["chosen_index"]] < max(root["root_visits"])
        )
        k = a["kind"] + "_" + str(len(a["rails"]))
        m[k + "_chosen"] += 1
        m[k + "_success"] += int(out["success"])
        m[k + "_verified_success"] += int(out["success"] and out["route"])
        for candidate in root["actions"]:
            if candidate["trials"]:
                raw = candidate["trials"][0]["aux"]
                m["raw_actor_attempts"] += 1
                m["raw_actor_unexecutable"] += int(raw[0] == 0)
                m["raw_actor_fouls"] += int(raw[1] == 1)
                m["raw_actor_route_hits"] += int(raw[2] == 1)
    return m


def summarize(pairs):
    """Each bootstrap draw resamples complete seed pairs, not independent shots."""
    totals = defaultdict(Counter)
    counts = Counter()
    scores = []
    n_pairs = 0
    for pair in pairs:
        n_pairs += 1
        outcomes = []
        for game, player in pair:
            totals["proposal"].update(stats(game, player))
            totals["opponent"].update(stats(game, 1 - player))
            counts[game["stop_reason"]] += 1
            if game["match_finished"]:
                won = int(game["match_winner"] == player)
                outcomes.append(won)
                counts["wins"] += won
                counts["completed"] += 1
                counts[
                    "break_first_wins"
                    if game["first_breaker"] == player
                    else "break_second_wins"
                ] += won
        if len(outcomes) == 2:
            counts[("both_lost", "split", "both_won")[sum(outcomes)]] += 1
            scores.append(sum(outcomes) / 2.0)
        else:
            counts["incomplete_pairs"] += 1
    for m in totals.values():
        for num, den, key in (
            ("fouls", "shots", "foul_rate"),
            ("legal_target_pots", "regular_shots", "pot_rate"),
            ("raw_actor_unexecutable", "raw_actor_attempts", "raw_unexecutable_rate"),
            ("raw_actor_route_hits", "raw_actor_attempts", "raw_route_match_rate"),
            ("physics", "decisions", "planning_calls_per_decision"),
            ("seconds", "decisions", "seconds_per_decision"),
        ):
            m[key] = m[num] / m[den] if m[den] else None
        executed = m["raw_actor_attempts"] - m["raw_actor_unexecutable"]
        m["raw_foul_rate_executed"] = (
            m["raw_actor_fouls"] / executed if executed else None
        )
    ci = None
    if len(scores) >= 2:
        bootstrap = (
            np.random.default_rng(43).choice(scores, (10000, len(scores))).mean(1)
        )
        ci = np.quantile(bootstrap, [0.025, 0.975]).tolist()
    return dict(
        pairs=n_pairs,
        matches=2 * n_pairs,
        counts=dict(counts),
        totals=dict(totals),
        win_rate_completed=counts["wins"] / counts["completed"]
        if counts["completed"]
        else None,
        win_rate_complete_pairs=float(np.mean(scores)) if scores else None,
        pair_bootstrap_95=ci,
    )
