"""Phase44. Multi-modal policy improvement with within-goal physical comparisons."""

from copy import deepcopy
from dataclasses import asdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.common.table import TABLE_LENGTH, TABLE_WIDTH
from src.game.nine_ball_position import POSITION_RADIUS_M
from src.micro.actor import GaussianActor

from .learning import Trainer, binary, masked, step
from .models import AUX, Actor, Macro, ModelSize, mlp
from .paths import ACTION_DIM

VERSION = "nine-ball/route-4.4"
OBS = 72 + ACTION_DIM


class ShotScorer(nn.Module):
    """Score actions, not mode IDs. All members see the same goal and different shots."""

    def __init__(self, d):
        super().__init__()
        self.context = mlp(OBS, d, d)
        self.action = mlp(5, d, d)
        self.joint = mlp(3 * d, d, 1 + AUX + 1)

    def forward(self, obs, actions):
        s = self.context(obs)[:, None, :]
        a = self.action(actions)
        return self.joint(torch.cat((s.expand_as(a), a, a * s), dim=-1))


def utility(pred):
    # Q, foul, ordered contact and joint success are conditional on execution.
    q = pred[..., 0].clamp(-2, 3.25)
    p = pred[..., 1:].sigmoid()
    played = q - p[..., 1] + 0.5 * p[..., 2] + p[..., -1]
    return p[..., 0] * played - 3.5 * (1 - p[..., 0])


class MultiActor(nn.Module):
    def __init__(self, size):
        super().__init__()
        d = size.width
        self.reference = Actor(size).requires_grad_(False)
        self.table = deepcopy(self.reference.table).requires_grad_(True)
        self.head = mlp(d + ACTION_DIM + 10, d, 15)
        nn.init.normal_(self.head[-1].weight, std=0.003)
        nn.init.zeros_(self.head[-1].bias)
        self.scorers = nn.ModuleList(ShotScorer(d) for _ in range(2))
        self.register_buffer("ready", torch.tensor(False))

    def propose(self, obs):
        # Reuse a potting policy on the same pocket/path as an additional starting
        # point for position play. Neither shot is guaranteed to be executable.
        direct = obs.clone()
        position = obs[:, 74:75] == 1
        direct[:, 73:74] += obs[:, 74:75]
        direct[:, 74] = 0
        direct[:, 98:101] = 0
        with torch.no_grad():
            ref, pot = self.reference(torch.cat((obs, direct))).chunk(2)
            pot = torch.where(position, pot, ref)
        _, h = self.table(obs[:, :72], obs[:, None, 72:])
        x = torch.cat((h[:, 0], obs[:, 72:], ref, pot), -1)
        offsets = self.head(x).reshape(-1, 3, 5)
        # Three trainable hypotheses, including a free one for distant solutions.
        centres = torch.stack((ref, pot, torch.zeros_like(ref)), dim=1)
        learned = (torch.atanh(centres.clamp(-0.9999, 0.9999)) + offsets).tanh()
        return torch.cat((ref[:, None], pot[:, None], learned), dim=1)

    def predict(self, obs, actions):
        return torch.stack([head(obs, actions) for head in self.scorers])

    def forward(self, obs):
        if not bool(self.ready):
            return self.reference(obs)
        return self.select(obs)[0]

    def select(self, obs):
        bank = self.propose(obs)
        prediction = self.predict(obs, bank)
        scores = utility(prediction).amin(0)
        # Conservative policy improvement: prefer the incumbent on ties.
        scores[:, 0] += 0.03
        choice = scores.argmax(-1)
        idx = torch.arange(len(bank), device=obs.device)
        action = bank[idx, choice]
        feasible = prediction[:, idx, choice, 1].sigmoid().mean(0)
        return action, choice, feasible


class RefinedModel(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size
        self.actor = MultiActor(size)
        self.macro = Macro(size)
        self.breaker = GaussianActor(108, 5, size.breaker).requires_grad_(False)

    @classmethod
    def from_parent(cls, parent):
        net = cls(parent.size)
        net.actor.reference.load_state_dict(parent.actor.state_dict())
        net.actor.table.load_state_dict(parent.actor.table.state_dict())
        net.macro.load_state_dict(parent.macro.state_dict())
        net.breaker.load_state_dict(parent.breaker.state_dict())
        return net.eval()

    def pack(self):
        return dict(kind=VERSION, size=asdict(self.size), weights=self.state_dict())

    @classmethod
    def unpack(cls, data, device="cpu"):
        if data.get("kind") != VERSION:
            raise ValueError("Expected a Phase44 checkpoint")
        net = cls(ModelSize(**data["size"]))
        net.load_state_dict(data["weights"], strict=True)
        return net.to(device).eval()


def group(obs, trials):
    """Keep the whole comparison set together. Never impute unobserved outcomes."""
    a = np.asarray([t["action"] for t in trials], np.float32)
    aux = np.asarray([t["aux"] for t in trials], np.float32)
    r = np.asarray([t["reward"] or 0 for t in trials], np.float32)
    if (
        a.shape != (len(trials), 5)
        or not np.isfinite(a).all()
        or (np.abs(a) > 1).any()
        or not np.isfinite(r).all()
        or aux.shape != (len(a), AUX)
        or not np.isin(aux[:, 0], [0, 1]).all()
        or not np.isin(aux[aux[:, 0] == 1], [0, 1]).all()
    ):
        raise ValueError("Invalid action group")
    success = (aux[:, 6] == 1) & (aux[:, 2] == 1) & (aux[:, 1] == 0)
    stops = []
    for i, t in enumerate(trials):
        if "achieved_stop" not in t:
            continue
        xy = np.asarray(t["achieved_stop"], np.float32)
        if (
            not t.get("exact")
            or aux[i, :3].tolist() != [1, 0, 1]
            or not (obs[73] or obs[74])
            or xy.shape != (2,)
            or not ((xy >= 0) & (xy <= [TABLE_WIDTH, TABLE_LENGTH])).all()
        ):
            raise ValueError("Unverified achieved goal")
        stops.append((i, xy))
    return int(success.any()), (obs, a, aux, r, stops)


def hindsight(obs, xy):
    # Only the actor's imitation input changes. Neither reward nor search is relabelled.
    result = obs.copy()
    result[72:76] = (0, 0, 1, 0)
    result[98:101] = (
        *np.divide(xy, (TABLE_WIDTH, TABLE_LENGTH)),
        POSITION_RADIUS_M / np.hypot(TABLE_WIDTH, TABLE_LENGTH),
    )
    return result


def scorer_loss(pred, labels, reward):
    """All invalid trials train executability only. Never rank across unrelated goals."""
    valid = labels[..., 0] == 1
    joint = (
        (labels[..., 1] == 0) & (labels[..., 2] == 1) & (labels[..., 6] == 1)
    ).float()
    targets = torch.cat((labels, joint.masked_fill(~valid, -1)[..., None]), -1)
    # An invalid shot has one label, a valid one has eight. Average independently
    # to keep the feasibility gradient from getting diluted by the other tasks.
    targets = targets.expand_as(pred[..., 1:])
    aux = binary(pred[..., 1], targets[..., 0]) + binary(
        pred[..., 2:], targets[..., 1:]
    )
    value = masked((pred[..., 0] - reward).square().mean(0), valid)
    actual = reward - labels[..., 1] + 0.5 * labels[..., 2] + joint
    better = (
        valid[:, :, None]
        & valid[:, None, :]
        & (actual[:, :, None] > actual[:, None, :] + 0.2)
    )
    scores = utility(pred)
    margin = scores.unsqueeze(-1) - scores.unsqueeze(-2)
    rank = masked(F.softplus(-margin).mean(0), better)
    return value + 2 * aux + 0.5 * rank, rank


def mode_loss(modes, target, weight):
    loss = F.smooth_l1_loss(
        modes, target[:, None].expand_as(modes), reduction="none", beta=0.04
    )
    cost = (loss * modes.new_tensor([1, 8, 1, 1, 1])).mean(-1)
    # Each verified action updates only its nearest trainable proposal.
    return (cost.min(dim=1).values * weight).sum() / weight.sum().clamp_min(1)


class RefinementTrainer(Trainer):
    def __init__(self, model):
        self.net = model
        self.device = next(model.parameters()).device
        a = model.actor
        self.opts = {
            "macro": torch.optim.AdamW(
                model.macro.parameters(), lr=2e-5, weight_decay=1e-4
            ),
            "rank": torch.optim.AdamW(
                a.scorers.parameters(), lr=2e-4, weight_decay=1e-4
            ),
            "modes": torch.optim.AdamW(
                [
                    dict(params=a.table.parameters(), lr=3e-5),
                    dict(params=a.head.parameters(), lr=2e-4),
                ],
                weight_decay=1e-4,
            ),
        }

    def fit_scorers(self, batch):
        obs, actions, labels, rewards, _ = zip(*batch)
        n = max(map(len, actions))

        def pad(xs, fill):
            return self.tensor(
                [
                    np.pad(
                        x,
                        [(0, n - len(x))] + [(0, 0)] * (x.ndim - 1),
                        constant_values=fill,
                    )
                    for x in xs
                ]
            )

        pred = self.net.actor.predict(self.tensor(obs), pad(actions, 0))
        loss, rank = scorer_loss(pred, pad(labels, -1), pad(rewards, 0))
        step(loss, self.opts["rank"])
        return dict(critic=float(loss.detach()), rank=float(rank.detach()))

    def fit_modes(self, batch, rng):
        xs, ys, weights = [], [], []
        relabels = 0
        for obs, a, labels, r, stops in batch:
            good = (labels[:, 0] == 1) & (labels[:, 1] == 0) & (labels[:, 2] == 1)
            wins = good & (labels[:, 6] == 1)
            if good.any():
                if wins.any():
                    i = rng.choice(np.flatnonzero(wins))
                    w = 1.0
                else:
                    i = np.argmax(np.where(good, r, -np.inf))
                    # Lower-weight fallback for rare kicks. Do not clone a foul or a miss
                    # of the intended first ball even when every other trial failed.
                    w = 0.35 if r[i] >= 1.5 else 0.06
                xs.append(obs)
                ys.append(a[i])
                weights.append(w)
            if stops:
                i, xy = stops[rng.integers(len(stops))]
                xs.append(hindsight(obs, xy))
                ys.append(a[i])
                weights.append(0.5)
                relabels += 1
        if not xs:
            return dict(imitation=None, hindsight=0)
        modes = self.net.actor.propose(self.tensor(xs))[:, 2:]
        loss = mode_loss(modes, self.tensor(ys), self.tensor(weights))
        step(loss, self.opts["modes"])
        self.net.actor.ready.fill_(True)
        return dict(imitation=float(loss.detach()), hindsight=relabels)
