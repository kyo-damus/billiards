import numpy as np
import torch

from scripts.experiments import train_phase41_position_witness_bc as bc
from src.micro.actor import GaussianActor


def test_board_split_excludes_unsampled_holdout_and_duplicates(monkeypatch):
    monkeypatch.setattr(bc, "sample_keys", lambda s: (s.encode(), None))
    train, holdout, overlap = bc.board_split(
        ["a", "b", "b", "c", "d"], ["a", "c", "e"],
        train_limit=10, holdout_limit=1, seed=1)
    assert set(train) == {"b", "d"}
    assert len(holdout) == 1
    assert overlap == 2


def test_witness_action_matches_exact_grid(monkeypatch):
    monkeypatch.setattr(bc, "reference_angle_deg", lambda *a: 33.0)
    for action in bc._PROBES:
        shot = bc._DECODER.decode(action, 33.0)
        np.testing.assert_allclose(bc.witness_action(None, None, shot), action)


def test_bc_step_finite_and_updates_actor():
    torch.manual_seed(1)
    actor = GaussianActor(108, 5, 16)
    opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
    x = torch.randn(8, 108)
    y = torch.full((8, 5), 0.4)
    anchor = torch.randn(8, 108)
    with torch.no_grad():
        am, ast = actor(anchor)
    before = actor.mu_head.weight.detach().clone()
    loss = bc.bc_step(actor, opt, x, y, anchor, am, ast, 1.0)
    assert np.isfinite(loss).all()
    assert not torch.equal(before, actor.mu_head.weight)
