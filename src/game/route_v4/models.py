"""Independent upper/lower set encoders, strict transfer and one-shot SAC."""

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn import functional as F

from src.game.nine_ball_learned_agent import NineBallMicroSACAgent
from src.game.nine_ball_policy_v3 import load_macro_policy
from src.game.nine_ball_value_v3 import load_state_v_v3
from src.macro.candidate_policy import MacroCandidatePolicyNetwork
from src.macro.value import MacroValueNetwork
from src.micro.actor import GaussianActor

from .paths import ACTION_DIM

VERSION = "nine-ball/route-4.1"
# Heads: executable, foul, ordered route, scratch, wrong/no contact, no rail, objective
AUX = 7


@dataclass(frozen=True)
class ModelSize:
    width: int = 192
    blocks: int = 4
    actor: int = 256
    policy: int = 128
    value: int = 128
    breaker: int = 256


def mlp(din, width, dout):
    return nn.Sequential(
        nn.Linear(din, width),
        nn.LayerNorm(width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, dout),
    )


def zero_end(net):
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


class Table(nn.Module):
    """One token per numbered ball, plus a context token. Positions relative to cue too."""

    def __init__(self, size, state_dim):
        super().__init__()
        d = size.width
        self.ball = nn.Linear(6, d)
        self.identity = nn.Embedding(10, d)
        self.context = nn.Linear(state_dim - 64, d)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d,
                8,
                4 * d,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            size.blocks,
            norm=nn.LayerNorm(d),
            enable_nested_tensor=False,
        )
        for block in self.encoder.layers:
            for p in block.parameters():
                if p.ndim > 1:
                    nn.init.xavier_uniform_(p)
        self.query = mlp(ACTION_DIM, d, d)
        self.attend = nn.MultiheadAttention(d, 8, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, states, aims=None):
        balls = states[:, :40].reshape(-1, 10, 4)
        delta = balls[..., 2:] - balls[:, :1, 2:]
        x = self.ball(torch.cat([balls, delta], dim=-1)) + self.identity.weight
        x = torch.cat((self.context(states[:, 64:])[:, None], x), dim=1)
        tokens = self.encoder(x)
        if aims is None:
            return tokens[:, 0]
        q = self.query(aims)
        h = self.attend(q, tokens, tokens, need_weights=False)[0]
        return tokens[:, 0], self.norm(q + h + tokens[:, :1])


class Macro(nn.Module):
    def __init__(self, size):
        super().__init__()
        d = size.width
        self.table = Table(size, 78)
        self.base_policy = MacroCandidatePolicyNetwork(78, 36, size.policy)
        self.base_value = MacroValueNetwork(78, size.value)
        self.value_delta = zero_end(mlp(d, d, 1))
        self.head = zero_end(mlp(d, d, 2 + AUX))

    def value(self, states, features=None):
        features = self.table(states) if features is None else features
        # Start close to the bounded Phase29 value, with a differentiable residual.
        base = self.base_value(states).clamp(-0.995, 0.995)
        return torch.tanh(torch.atanh(base) + self.value_delta(features))

    def forward(self, states, aims, group_sizes):
        h, features = self.table(states, aims)
        merged = torch.cat(
            (states[:, None].expand(-1, aims.size(1), -1), aims[:, :, :36]), dim=-1
        )
        old = self.base_policy.network(merged).squeeze(-1)
        out = self.head(features)
        aux = out[..., 2:]
        # One prior mass per tactical group at equal scores. Learn the risk from
        # all observed alternatives, including shots the final guard rejected.
        prob = aux.sigmoid()
        logits = (
            old
            + out[..., 0]
            - group_sizes.log()
            + 0.8 * prob[..., 0]
            - 1.4 * prob[..., 1]
            + 0.45 * prob[..., 2]
            + 0.5 * prob[..., 6]
        )
        return logits, self.value(states, h).squeeze(-1), out[..., 1].tanh(), aux


class Actor(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.table = Table(size, 72)
        self.base = GaussianActor(108, 5, size.actor).requires_grad_(False)
        self.head = zero_end(mlp(size.width, size.width, 10))

    def forward(self, obs, sample=False):
        _, h = self.table(obs[:, :72], obs[:, None, 72:])
        offset, scale = self.head(h[:, 0]).chunk(2, dim=-1)
        base, _ = self.base(obs[:, :108])
        mu = base + offset
        if not sample:
            return mu.tanh()
        # Initial angle std ~0.25 degrees. Broader perturbations are sampled separately.
        std = (
            (scale + scale.new_tensor([-2.1, -3.7, -2.5, -2.4, -2.4]))
            .clamp(-7.0, -0.7)
            .exp()
        )
        dist = Normal(mu, std)
        x = dist.rsample()
        logp = (dist.log_prob(x) - 2 * (math.log(2) - x - F.softplus(-2 * x))).sum(-1)
        return x.tanh(), logp, mu.tanh(), base.tanh()


class Critics(nn.Module):
    """Independent twin regressors. All rewards are terminal at the single-shot scale."""

    def __init__(self, size):
        super().__init__()
        self.twin = nn.ModuleList(
            [mlp(72 + ACTION_DIM + 5, 2 * size.width, 1 + AUX) for _ in range(2)]
        )

    def forward(self, obs, action):
        x = torch.cat((obs, action), dim=-1)
        y = torch.stack([net(x) for net in self.twin])
        return y[:, :, 0], y[:, :, 1:]


class Model(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size
        self.actor, self.critics, self.macro = Actor(size), Critics(size), Macro(size)
        self.breaker = GaussianActor(108, 5, size.breaker).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(math.log(0.01)))

    @classmethod
    def transfer(cls, micro, policy, value, width, blocks):
        a = NineBallMicroSACAgent(micro)
        if a.frozen_break_actor is None:
            raise ValueError("A shared frozen break actor is required")
        p, h = load_macro_policy(policy, device="cpu", state_dim=78)
        v, meta = load_state_v_v3(value, match_aware=True)
        if meta["state_dim"] != 78:
            raise ValueError("Need a match-aware V")
        m = cls(
            ModelSize(
                width,
                blocks,
                a.actor.fc1.out_features,
                h,
                meta["hidden_dim"],
                a.frozen_break_actor.fc1.out_features,
            )
        )
        for target, source in (
            (m.actor.base, a.actor),
            (m.breaker, a.frozen_break_actor),
            (m.macro.base_policy, p),
            (m.macro.base_value, v),
        ):
            target.load_state_dict(source.state_dict())
        return m

    def pack(self):
        return dict(kind=VERSION, size=asdict(self.size), weights=self.state_dict())

    @classmethod
    def unpack(cls, data, device="cpu"):
        if data.get("kind") != VERSION:
            raise ValueError("Expected a Phase43 route checkpoint")
        model = cls(ModelSize(**data["size"]))
        model.load_state_dict(data["weights"], strict=True)
        return model.to(device).eval()
