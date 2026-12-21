"""Chen & Li (CoG 2019) adaptation: independent CNN, renewal search, TD and imitation."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.common.table import POCKET_POSITIONS, TABLE_LENGTH, TABLE_WIDTH
from src.game.nine_ball_agents import ShotPlan
from src.game.nine_ball_physics_guard import InvalidPhysicalTransition

from .opponents import Controlled
from .paths import geometric_aims
from .search import decode

SHAPE = (10, 62, 125)
CHEN_VERSION = "chen-li-nine-ball-1"


def pixel(p):
    return tuple(
        np.rint(np.asarray(p) * [61 / TABLE_WIDTH, 124 / TABLE_LENGTH])
        .astype(int)
        .clip([0, 0], [61, 124])
    )


def line(img, a, b):
    x, y = pixel(a), pixel(b)
    pts = np.rint(
        np.linspace(x, y, 1 + max(abs(x[0] - y[0]), abs(x[1] - y[1])))
    ).astype(int)
    img[pts[:, 0], pts[:, 1]] = 1


def render(state, goals):
    """Table I channels: cue, target, next three, all, selected/final paths, rails, holes."""
    planes = np.zeros(SHAPE, np.uint8)
    balls = [0] + sorted(state.on_table_object_balls())
    for j, n in enumerate(balls):
        xy = state.ball_positions[state.array_index_for_ball(n)]
        x, y = pixel(xy)
        region = np.s_[max(x - 1, 0) : x + 2, max(y - 1, 0) : y + 2]
        if j < 5:
            planes[j][region] = 1
        planes[5][region] = 1
    planes[8, [0, -1], :] = 1
    planes[8, :, [0, -1]] = 1
    for hole in POCKET_POSITIONS.values():
        line(planes[7], state.ball_positions[state.array_index_for_ball(9)], hole)
        x, y = pixel(hole)
        patch = np.s_[max(0, x - 2) : x + 3, max(0, y - 2) : y + 3]
        planes[9][patch] = 1
        planes[8][patch] = 0
    images = np.repeat(planes[None], len(goals), axis=0)
    for img, g in zip(images, goals):
        ball = state.ball_positions[state.array_index_for_ball(g.target_ball)]
        path = (*g.path.points, ball)
        if g.target_pocket is not None:
            path += (POCKET_POSITIONS[g.target_pocket],)
        for a, b in zip(path, path[1:]):
            line(img[6], a, b)
    return images


class ChenCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        cin = 10
        for cout, k, stride in ((64, 7, 3), (128, 5, 1), (256, 3, 1)):
            for _ in range(2):
                layers.extend([nn.Conv2d(cin, cout, k, stride, k // 2), nn.ReLU()])
                cin = cout
        self.body = nn.Sequential(
            *layers, nn.Flatten(), nn.Linear(256 * 7 * 14, 512), nn.ReLU()
        )
        self.q = nn.Linear(512, 1)
        self.actor = nn.Linear(512, 5)

    def forward(self, x):
        h = self.body(x)
        return self.q(h).squeeze(-1).tanh(), self.actor(h).tanh()


class Chen(Controlled):
    def __init__(
        self,
        breaker,
        max_rails,
        seed,
        net,
        *,
        patience=200,
        cap=1000,
        breadth=16,
        train=False,
    ):
        super().__init__(breaker, max_rails, seed)
        if min(patience, cap, breadth) < 1:
            raise ValueError("Invalid renewal budget")
        self.net, self.patience, self.cap, self.breadth, self.collect = (
            net.eval(),
            patience,
            cap,
            breadth,
            train,
        )

    def options(self, s):
        goals = geometric_aims(s, self.max_rails, 1)
        pots = [g for g in goals if g.target_pocket is not None]
        # Retain multiple pockets and reflection counts before additional paths.
        pots.sort(key=lambda g: (len(g.path.rails), g.path.length))
        return (pots or goals)[: self.breadth]

    def estimate(self, s):
        goals = self.options(s)
        x = render(s, goals)
        q, pi = self.net(torch.as_tensor(x, device=self.device, dtype=torch.float32))
        return goals, x, q.cpu().numpy(), pi.cpu().numpy()

    def ordinary(self, s, c, rng):
        goals, x, q, pi = self.estimate(s)
        visits = np.zeros(len(q))
        best, segment, top = {}, [], -1.0
        for t in range(self.cap):
            unseen = np.flatnonzero(visits == 0)
            if len(unseen):
                j = int(unseen[np.argmax(q[unseen])])
            else:
                j = int(np.argmax(0.95 * q + 0.05 * np.sqrt(t / visits)))
            a = pi[j]
            if visits[j]:
                a = np.clip(
                    a + rng.normal(0, [0.14, 0.04, 0.1, 0.1, 0.1]), -1, 1
                ).astype(np.float32)
            visits[j] += 1
            g = goals[j]
            shot = decode(g, a)
            try:
                _, r = self.simulate(s, c, g, shot)
            except InvalidPhysicalTransition:
                # Never give impossible transitions a TD label.
                continue
            if r.rack_winner is not None:
                target = 1.0 if r.rack_winner == s.current_player else -1.0
            elif r.foul or r.turn_changed or g.target_ball not in r.newly_pocketed:
                target = -1.0
            else:
                target = 0.95 * float(max(self.estimate(r.next_state)[2]))
            if j not in best or target > best[j][0]:
                best[j] = target, a, shot
            segment.append(target)
            if target - top > 2 * np.std(segment) / math.sqrt(len(segment)):
                top = target
                segment.clear()
            elif len(segment) >= self.patience and visits.min() >= 1:
                break
        if not best:
            # Preserve play when only a cue-clearance retry works. Exclude it from imitation.
            for j in np.argsort(-q):
                g = goals[j]
                try:
                    shot = self.checked(s, c, g, decode(g, pi[j]))[0]
                except InvalidPhysicalTransition:
                    continue
                return ShotPlan(
                    g.target_ball, shot, "CHEN_CLEARANCE", g.target_pocket, g
                )
            raise InvalidPhysicalTransition(
                "Chen: every attempted path was unavailable"
            )
        j = max(best, key=lambda k: float(q[k]))
        target, a, shot = best[j]
        g = goals[j]
        trace = dict(
            chen_version=CHEN_VERSION, visits=int(visits.sum()), rails=g.path.rails
        )
        if self.collect:
            trace.update(
                image=np.packbits(x[j]).tobytes().hex(), td=target, action=a.tolist()
            )
        return ShotPlan(g.target_ball, shot, "CHEN_LI", g.target_pocket, g, trace)


def train_batch(model, opt, batch):
    images = np.stack(
        [
            np.unpackbits(
                np.frombuffer(bytes.fromhex(row["image"]), dtype=np.uint8),
                count=math.prod(SHAPE),
            ).reshape(SHAPE)
            for row in batch
        ]
    )

    def tensor(a):
        return torch.as_tensor(
            a, dtype=torch.float32, device=next(model.parameters()).device
        )

    q, a = model(tensor(images))
    td = F.mse_loss(q, tensor([r["td"] for r in batch]))
    bc = (a - tensor([r["action"] for r in batch])).square().sum(dim=-1).mean()
    opt.zero_grad(set_to_none=True)
    ((td + bc) / 2).backward()
    nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
    opt.step()
    return dict(td=float(td.detach()), imitation=float(bc.detach()))
