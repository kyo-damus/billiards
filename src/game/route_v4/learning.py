"""Versioned replay for paired route actions. Never fabricate physical rewards."""

from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from scripts.build_nine_ball_macro_returns_v3 import (
    logged_match_positions,
    read_state_and_goal,
)

from .models import AUX, VERSION
from .paths import ACTION_DIM, MAX_RAILS, NAMES, rail_prefix
from .search import teacher


def surplus_target(visits, guarded):
    """Count search preference after the one mandatory test of each root edge."""
    surplus = np.where(guarded > 0, np.maximum(np.asarray(visits) - 1, 0), 0)
    if not surplus.sum():
        return guarded
    return (surplus / surplus.sum()).astype(np.float32)


def examples(game, *, grouped=False):
    if game.get("evaluation"):
        raise ValueError("Evaluation games cannot enter replay")
    rows = game["trajectory"]
    if not rows:
        return
    for row, pos in zip(rows, logged_match_positions(game, rows)):
        x, chosen = read_state_and_goal(row, pos)
        report = row["chosen_action"]["macro_search"]
        if (
            report.get("route_version") != VERSION
            or report["position_witness_fallback_enabled"]
            or report["kick_recovery_enabled"]
            or report["break_recovery_enabled"]
        ):
            raise ValueError("Training requires unassisted route self-play")
        if grouped != bool(report.get("comparison_trials")):
            raise ValueError("Incompatible self-play trial format")
        actions = report["actions"]
        y = np.array([a["features"] for a in actions], np.float32)
        i = report["chosen_index"]
        target = np.asarray(teacher(report), np.float32)
        if (
            y.shape != (len(target), ACTION_DIM)
            or not np.isfinite(y).all()
            or not np.array_equal(y[i, :36], chosen)
            or not np.allclose(report["policy_target"], target)
        ):
            raise ValueError("Route features or policy targets corrupted")
        if grouped:
            target = surplus_target(report["root_visits"], target)
        measured = actions[i]["outcome"]
        if measured is not None:
            phys = row["physical"]
            if (
                tuple(measured["actual"]) != rail_prefix(phys["events"])
                or measured["aux"][1] != int(row["rule_result"]["foul"])
                or measured["route"]
                != (
                    tuple(actions[i]["rails"]) == tuple(measured["actual"])
                    and phys["first_contact_ball"]
                    == row["chosen_action"]["target_ball"]
                )
            ):
                raise ValueError("Search and live physics disagree")
        z = (
            (1.0 if row["player"] == game["match_winner"] else -1.0)
            if game["match_finished"]
            else None
        )
        aux = np.full((len(actions), AUX), -1.0, np.float32)
        for j, action in enumerate(actions):
            rails = tuple(action["rails"])
            if len(rails) > MAX_RAILS:
                raise ValueError("Too many planned rails")
            expected = np.zeros((MAX_RAILS, len(NAMES)), dtype=np.float32)
            for k, rail in enumerate(rails):
                expected[k, NAMES.index(rail)] = 1.0
            if not np.array_equal(y[j, 42:].reshape(MAX_RAILS, 8)[:, :6], expected):
                raise ValueError("Ordered rail features disagree with planned route")
            trials = action["trials"]
            if not trials:
                continue
            if trials[0]["source"] != "actor":
                raise ValueError("Upper risk target must come from the raw actor")
            aux[j] = trials[0]["aux"]
            obs = np.concatenate((x[:72], y[j]))
            for trial in trials:
                if trial["source"] not in (
                    "actor",
                    "exploration",
                    "verified_probe",
                    "policy_sample",
                ):
                    raise ValueError("Assisted action cannot train the actor")
                if (trial["reward"] is None) != (trial["aux"][0] == 0):
                    raise ValueError("Unexecuted shot cannot have a reward")
                if trial["reward"] is None:
                    if trial["aux"][1:] != [-1] * (AUX - 1):
                        raise ValueError("Unexecuted shot has physical labels")
                elif bool(trial["aux"][2]) != (
                    tuple(trial["actual"]) == rails and trial["aux"][4] == 0
                ):
                    raise ValueError("Trial route label contradicts physical contacts")
                if grouped:
                    continue
                teach = int(
                    trial["aux"][6] == 1
                    and trial["aux"][2] == 1
                    and trial["aux"][1] == 0
                )
                bucket = (action["kind"], len(action["rails"]), teach)
                yield (
                    bucket,
                    (
                        obs,
                        np.array(trial["action"], np.float32),
                        trial["reward"],
                        np.array(trial["aux"], np.float32),
                        teach,
                    ),
                )
            if grouped:
                from .refinement import group

                teach, data = group(obs, trials)
                yield (action["kind"], len(rails), teach), data
        yield "macro", (x, y, report["groups"], target, i, z, aux)


class Replay:
    """Bounded reservoir per tactical objective, route depth and success stratum."""

    def __init__(self, seed, limit=8192):
        self.rng = np.random.default_rng(seed)
        self.data, self.seen = defaultdict(list), defaultdict(int)
        self.limit = limit

    def add(self, key, value):
        self.seen[key] += 1
        limit = self.limit * 4 if key == "macro" else self.limit
        pool = self.data[key]
        if len(pool) < limit:
            pool.append(value)
        else:
            i = self.rng.integers(self.seen[key])
            if i < limit:
                pool[i] = value

    def sample(self, n, macro=False, *, natural=False):
        keys = [k for k in self.data if (k == "macro") == macro]
        if not keys:
            raise ValueError("No examples of the requested type")
        # Include natural frequencies alongside rare successful kicks.
        freq = np.asarray([self.seen[k] for k in keys], float)
        w = 0.5 / len(keys) + 0.5 * freq / freq.sum()
        if natural:
            w = freq / freq.sum()
        pools = [self.data[keys[j]] for j in self.rng.choice(len(keys), n, p=w)]
        return [p[self.rng.integers(len(p))] for p in pools]


def masked(loss, mask):
    return (loss * mask).sum() / mask.sum().clamp_min(1)


def binary(pred, y):
    return masked(
        F.binary_cross_entropy_with_logits(pred, y.clamp_min(0), reduction="none"),
        y >= 0,
    )


def step(loss, opt):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [p for g in opt.param_groups for p in g["params"]], 2.0, error_if_nonfinite=True
    )
    opt.step()


class Trainer:
    def __init__(self, model, lr=5.0e-5):
        self.net = model
        self.device = next(model.parameters()).device
        self.opts = {
            k: torch.optim.AdamW(
                [p for p in getattr(model, k).parameters() if p.requires_grad],
                lr=lr,
                weight_decay=1.0e-4,
            )
            for k in ("actor", "critics", "macro")
        }
        self.opts["alpha"] = torch.optim.Adam([model.log_alpha], lr=lr)

    def tensor(self, a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.device)

    def macro(self, batch):
        x, y, g, t, i, z, aux = zip(*batch)
        n = max(map(len, y))

        def pad(values, fill):
            return self.tensor(
                [
                    np.pad(
                        a,
                        [(0, n - len(a))] + [(0, 0)] * (np.ndim(a) - 1),
                        constant_values=fill,
                    )
                    for a in values
                ]
            )

        groups = pad(g, 0.0)
        logits, v, q, risk = self.net.macro(
            self.tensor(x), pad(y, 0.0), groups.clamp_min(1)
        )
        logp = logits.masked_fill(groups == 0, -1.0e9).log_softmax(-1)
        policy = -(pad(t, 0.0) * logp).sum(-1).mean()
        returns = self.tensor([a or 0.0 for a in z])
        valid = self.tensor([a is not None for a in z])
        # Match value and chosen-only Q. Never label unplayed alternatives with match winner.
        value = masked((v - returns).square(), valid)
        selected = q.gather(1, self.tensor(i).long()[:, None]).squeeze(1)
        qloss = masked((selected - returns).square(), valid)
        outcome = binary(risk, pad(aux, -1.0))
        step(policy + value + 0.5 * qloss + outcome, self.opts["macro"])
        return dict(
            policy=float(policy.detach()),
            value=float(value.detach()),
            selected_q=float(qloss.detach()),
            risk=float(outcome.detach()),
        )

    def micro(self, batch, *, warmup=False):
        x, a, r, labels, demo = zip(*batch)
        x, a, y, demo = map(self.tensor, (x, a, labels, demo))
        rewards = self.tensor([v or 0.0 for v in r])
        qs, aux = self.net.critics(x, a)
        # For invalid requests supervise only physical executability.
        loss = masked((qs - rewards).square().mean(0), y[:, 0]) + binary(
            aux, y.expand_as(aux)
        )
        step(loss, self.opts["critics"])
        out = {"critic": float(loss.detach())}
        if warmup:
            return out
        sampled, logp, mu, anchor = self.net.actor(x, sample=True)
        self.net.critics.requires_grad_(False)
        qs, aux = self.net.critics(x, sampled)
        prob = aux.mean(0).sigmoid()
        # One-step SAC with learned constraints and a small trust region on direct shots.
        # Q and foul are conditional on execution. Suppress unsupported Q estimates
        # for blocked shots. The feasibility cost only enters policy optimization.
        conditional = (
            qs.min(0).values.clamp(-2.0, 3.25) - prob[:, 1] + 0.25 * prob[:, 2]
        )
        score = prob[:, 0] * conditional - 3.5 * (1 - prob[:, 0])
        trust = masked(
            (mu - anchor).square().mean(-1), x[:, 72 + 42 :].abs().sum(-1) == 0
        )
        # Use physics-verified successes only. Regress one action per trial in path space.
        imitation = masked(
            ((mu - a).square() * x.new_tensor([1.0, 8.0, 1.0, 1.0, 1.0])).mean(-1), demo
        )
        actor = (
            (self.net.log_alpha.exp().detach() * logp - score).mean()
            + 0.5 * trust
            + 2.0 * imitation
        )
        step(actor, self.opts["actor"])
        self.net.critics.requires_grad_(True)
        # Differential entropy target -8 for tightly concentrated five-dimensional shots.
        step(-(self.net.log_alpha * (logp.detach() - 8.0)).mean(), self.opts["alpha"])
        with torch.no_grad():
            self.net.log_alpha.clamp_(-9.0, -2.0)
        out.update(
            actor=float(actor.detach()),
            imitation=float(imitation.detach()),
            alpha=float(self.net.log_alpha.exp().detach()),
        )
        return out
