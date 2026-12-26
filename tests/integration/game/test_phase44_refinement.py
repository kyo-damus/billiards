"""Native contracts plus gradient, provenance and recovery checks for Phase44."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from scripts import phase44
from src.game.match import MatchPosition
from src.game.nine_ball_encoding_v3 import encode_macro_state
from src.game.nine_ball_rules import NineBallContext
from src.game.nine_ball_session import create_nine_ball_rack
from src.game.route_v4.learning import examples
from src.game.route_v4.models import Model, ModelSize
from src.game.route_v4.paths import encode_aim, geometric_aims
from src.game.route_v4.refinement import (
    RefinedModel,
    RefinementTrainer,
    group,
    hindsight,
    mode_loss,
    scorer_loss,
)
from src.game.route_v4.search import RouteAgent, SearchConfig


@pytest.fixture
def scene():
    state = create_nine_ball_rack(breaker=0, seed=45)
    pockets = np.zeros_like(state.ball_pocket_indices)
    pockets[[0, 1, 9]] = -1
    pos = np.zeros_like(state.ball_positions)
    pos[[0, 1, 9]] = np.random.default_rng(0).uniform([0.12, 0.12], [0.99, 2.1], (3, 2))
    return (
        replace(
            state, ball_pocket_indices=pockets, ball_positions=pos, break_shot=False
        ),
        NineBallContext(),
        MatchPosition(9, (0, 0), 0),
    )


@pytest.fixture
def models():
    torch.manual_seed(44)
    parent = Model(ModelSize(32, 1, 16, 16, 16, 16)).eval()
    return parent, RefinedModel.from_parent(parent)


def sample(scene):
    x = encode_macro_state(*scene)[:72]
    g = next(g for g in geometric_aims(scene[0], 3) if g.kind == "DIRECT_ATTACK")
    y = encode_aim(g)
    return np.r_[x, y], g


def test_transfer_and_same_pocket_counterfactual(scene, models):
    parent, net = models
    obs, g = sample(scene)
    pos = replace(
        g, kind="POSITION_ATTACK", cue_stop_xy=(0.31, 0.76), cue_stop_radius=0.1
    )
    new = hindsight(obs, (0.31, 0.76))
    np.testing.assert_allclose(new[72:], encode_aim(pos))
    x = torch.tensor(np.stack([obs, new]))
    assert torch.equal(net.actor(x), parent.actor(x))
    bank = net.actor.propose(x)
    assert bank.shape == (2, 5, 5)
    torch.testing.assert_close(bank[:, 0], parent.actor(x))
    torch.testing.assert_close(bank[1, 1], bank[0, 0])
    assert bank.abs().max() <= 1
    with pytest.raises(ValueError):
        RefinedModel.unpack(parent.pack())


def test_invalid_and_padding_only_supervise_executability():
    labels = torch.tensor(
        [[[0.0, -1, -1, -1, -1, -1, -1], [-1] * 7, [1, 0, 1, 0, 0, 0, 1]]]
    )
    pred = torch.zeros(2, 1, 3, 9, requires_grad=True)
    loss, rank = scorer_loss(pred, labels, torch.tensor([[50.0, 25.0, 2.0]]))
    loss.backward()
    assert rank == 0 and torch.isfinite(loss)
    assert torch.all(pred.grad[:, 0, 0, 1] > 0)
    assert pred.grad[:, 0, 0, :].count_nonzero() == 2
    assert not pred.grad[:, 0, 1].any()
    assert torch.all(pred.grad[:, 0, 2, 0] < 0)


def test_ranking_is_local_and_modes_do_not_average():
    y = torch.tensor([[[1.0, 0, 1, 0, 0, 0, 1], [1.0, 1, 0, 0, 1, 0, 0]]])
    pred = torch.zeros(2, 1, 2, 9, requires_grad=True)
    _, rank = scorer_loss(pred, y, torch.tensor([[2.0, -1.5]]))
    rank.backward()
    assert (pred.grad[:, 0, 0, 0] < 0).all() and (pred.grad[:, 0, 1, 0] > 0).all()
    modes = torch.tensor([[[-0.5] * 5, [0.5] * 5]], requires_grad=True)
    mode_loss(modes, torch.full((1, 5), 0.7), torch.ones(1)).backward()
    assert not modes.grad[:, 0].any() and (modes.grad[:, 1] < 0).all()


def test_achieved_goal_does_not_change_recorded_reward(scene, models):
    _, net = models
    obs, _ = sample(scene)
    t = dict(
        aux=[1, 0, 1, 0, 0, 0, 1],
        reward=1.8,
        action=[0.0, 0.0, -0.8, 0.0, 0.0],
        achieved_stop=[0.5, 0.7],
        exact=True,
    )
    ok, data = group(obs, [t])
    assert ok and obs[73] == 1
    with pytest.raises(ValueError):
        group(obs, [dict(t, exact=False)])
    with pytest.raises(ValueError):
        group(obs, [dict(t, aux=[1, 1, 1, 0, 0, 0, 0])])
    trainer = RefinementTrainer(net)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    trainer.fit_scorers([data])
    stats = trainer.fit_modes([data], np.random.default_rng(0))
    assert stats["hindsight"] == 1 and data[3][0] == pytest.approx(1.8)
    assert obs[73] == 1 and obs[74] == 0
    changed = {k for k, v in net.state_dict().items() if not torch.equal(v, before[k])}
    assert any(k.startswith("actor.head.") for k in changed)
    assert any(k.startswith("actor.scorers.") for k in changed)
    assert not any(k.startswith(("actor.reference.", "breaker.")) for k in changed)
    with torch.no_grad():
        x = torch.tensor(obs[None])
        assert torch.equal(net.actor(x), RefinedModel.unpack(net.pack()).actor(x))
    with pytest.raises(ValueError):
        list(examples({"evaluation": True}, grouped=True))


def test_training_trials_never_affect_the_live_choice(scene, models):
    _, net = models
    net.actor.ready.fill_(True)
    cfg = SearchConfig(simulations=12, depth=1, per_depth=1, probes=1)
    trees = [RouteAgent(net, replace(cfg, explore=n), None, 42).tree for n in (0, 2)]
    for tree in trees:
        tree.search(*scene)
    ev, train = [t.last_report for t in trees]
    assert "comparison_trials" not in ev and train["comparison_trials"]
    for k in ("root_visits", "chosen_index", "policy_target", "root_observed_foul"):
        assert train[k] == ev[k]
    assert trees[0].last_plan.shot == trees[1].last_plan.shot
    assert all(len(a["trials"]) <= 1 for a in ev["actions"])
    assert any(len(a["trials"]) >= 4 for a in train["actions"])
    for a, b in zip(ev["actions"], train["actions"]):
        if a["trials"]:
            assert "achieved_stop" not in a["trials"][0]
            assert a["trials"][0]["action"] == b["trials"][0]["action"]


def test_lineage_rejects_incompatible_runs(tmp_path):
    import json
    from types import SimpleNamespace

    (tmp_path / "manifest.json").write_text(
        json.dumps({"settings": {"rounds": 64}, "files": {"micro": "same"}})
    )
    args = SimpleNamespace(
        parent_root=tmp_path,
        stage="winter",
        seed=6000000,
        matches=32,
        rounds=48,
        race_to=9,
        max_rails=3,
        per_depth=2,
        depth=3,
        max_shots=160,
        simulations=128,
        probes=9,
    )
    md = {
        "micro": "same",
        "rules": "alternate-wpa",
        "race_to": 9,
        "max_rails": 3,
        "smoke": False,
        "split": "s",
        "seed_range": [4300000, 4400000],
    }
    run = {"files": {"split": "s", "parent": "p"}}
    pack = {"meta": md, "round": 63, "kind": phase44.PARENT}
    assert phase44.lineage(args, run, pack)["parent"] == "p"
    for changed in (
        dict(smoke=True),
        dict(race_to=2),
        dict(split="wrong"),
        dict(seed_range=[5999000, 6000001]),
    ):
        with pytest.raises(ValueError):
            phase44.lineage(args, run, dict(pack, meta=dict(md, **changed)))


def test_forced_visits_are_not_votes_and_guards_cannot_be_reversed():
    from src.game.route_v4.learning import surplus_target

    guarded = np.array([0.2, 0.6, 0.2, 0.0])
    np.testing.assert_array_equal(surplus_target([1, 3, 1, 8], guarded), [0, 1, 0, 0])
    tied = np.array([0.5, 0, 0.5])
    np.testing.assert_array_equal(surplus_target([1, 8, 1], tied), tied)


def test_selector_trusts_incumbent_on_ties_and_can_switch(scene, models, monkeypatch):
    _, net = models
    x = torch.from_numpy(sample(scene)[0][None])
    net.actor.ready.fill_(True)
    fake = torch.zeros(2, 1, 5, 9)
    monkeypatch.setattr(net.actor, "predict", lambda *_: fake)
    assert net.actor.select(x)[1].item() == 0
    fake[:, :, 4, 0] = 3
    fake[:, :, 4, 1] = 10
    choice, index, _ = net.actor.select(x)
    assert index.item() == 4
    torch.testing.assert_close(choice, net.actor.propose(x)[:, 4])
    fake[1, :, 4, 1] = -10
    assert net.actor.select(x)[1].item() == 0


def test_restart_matches_uninterrupted_training(tmp_path, monkeypatch, models, scene):
    """Fail just after a committed round, then restore all three optimizers."""
    from types import SimpleNamespace

    parent, _ = models
    obs, g = sample(scene)
    obs_group = group(
        obs,
        [
            dict(aux=[1, 0, 1, 0, 0, 0, 1], action=[0.3, 0, -0.7, 0, 0.1], reward=1.8),
            dict(aux=[0, -1, -1, -1, -1, -1, -1], action=[0] * 5, reward=None),
        ],
    )[1]
    macro = (
        encode_macro_state(*scene),
        encode_aim(g)[None],
        [1],
        [1.0],
        0,
        1.0,
        np.array([[1, 0, 1, 0, 0, 0, 1]], np.float32),
    )
    args = SimpleNamespace(
        race_to=2,
        seed=6000000,
        rounds=2,
        matches=1,
        updates=2,
        batch=2,
        capacity=4,
        warmup=1,
        split=None,
        stage="winter",
        keep_training_games=False,
    )

    def games(a, net, other, split, jobs):
        for path, seed, *_ in jobs:
            if (
                seed == 6000004
                and a.out.name == "restart"
                and not (a.out / "stopped").exists()
            ):
                (a.out / "stopped").touch()
                raise InterruptedError
            path.write_bytes(b"test")
            yield dict(match_finished=True, shots=1)

    monkeypatch.setattr(phase44.old, "games", games)
    monkeypatch.setattr(phase44, "partition", lambda *args: None)
    monkeypatch.setattr(
        phase44,
        "examples",
        lambda data, grouped: [("macro", macro), (("DIRECT_ATTACK", 0, 1), obs_group)],
    )
    monkeypatch.setattr(
        phase44, "audit", lambda net, dev: {"metrics": {"macro_top": {}}}
    )

    def run(label):
        args.out = tmp_path / label
        args.out.mkdir(exist_ok=True)
        torch.manual_seed(10)
        net = RefinedModel.from_parent(parent)
        return phase44.old.load(phase44.train(args, net, {}, []))

    baseline = run("baseline")
    with pytest.raises(InterruptedError):
        run("restart")
    restored = run("restart")
    for k, w in baseline["weights"].items():
        assert torch.equal(w, restored["weights"][k]), k
    assert not list(args.out.rglob("train_*.json.gz"))
    (args.out / "round_000" / "model.pt").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="mismatch"):
        run("restart")
