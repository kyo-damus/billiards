from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from scripts.experiments import train_phase42_witness_seeded_sac as phase
from scripts.train_nine_ball_micro_sac import restore_micro_checkpoint
from src.game.nine_ball_encoding_v3 import NineBallGoal
from src.game.nine_ball_physics_guard import InvalidPhysicalTransition
from src.micro.replay_buffer import ReplayBuffer
from src.micro.sac import SACAgent


def test_position_reward_increases_with_stop_accuracy(monkeypatch):
    sample = NS(selected_goal=NineBallGoal("POSITION_ATTACK", 1, 0, (0.5, 1.0), 0.1),
                state=NS())
    monkeypatch.setattr(phase, "micro_reward", lambda *a, **k: (2.1, True))
    for distance, success, expected in [(0.0, True, 5.1), (0.2, False, 2.1 + 1/3)]:
        monkeypatch.setattr(phase, "position_goal_metrics", lambda *a: {
            "continuation": True, "stop_distance_m": distance, "success": success})
        r, s = phase.reward_for(sample, None, None)
        assert r == pytest.approx(expected)
        assert s == success
    monkeypatch.setattr(phase, "position_goal_metrics", lambda *a: {
        "continuation": False, "stop_distance_m": None, "success": False})
    assert phase.reward_for(sample, None, None) == (2.1, False)


def test_native_rejection_not_replay(monkeypatch):
    sample = NS(selected_goal=NineBallGoal("POSITION_ATTACK", 1, 0, (0.5, 1), .1),
                state=NS(), context=NS())
    monkeypatch.setattr(phase, "conditioned_observation_v3", lambda *a: np.zeros(108))
    monkeypatch.setattr(phase, "reference_angle_deg", lambda *a: 0)
    def reject(*a):
        raise InvalidPhysicalTransition("native rejection")
    monkeypatch.setattr(phase, "execute_valid_training_shot", reject)
    from collections import Counter
    replay, counts = ReplayBuffer(), Counter()
    assert not phase.collect_one(sample, np.zeros(5), None, None, replay, counts)
    assert len(replay) == 0
    assert counts["physics_rejected"] == 1


def test_mixed_terminal_batch_and_critic_warmup():
    demo = ReplayBuffer()
    pools = {k: ReplayBuffer() for k in phase.KINDS}
    for i, pool in enumerate([demo, *pools.values()]):
        for _ in range(4):
            pool.push(np.zeros(108), np.full(5, i / 4), i, np.zeros(108), True)
    batch = phase.mixed_batch(demo, pools, 16, "cpu")
    assert batch[0].shape == (16, 108)
    assert torch.equal(batch[2].flatten(), torch.arange(4).repeat_interleave(4).float())
    agent = SACAgent(108, 5, hidden_dim=16, device="cpu")
    actor_before = [p.detach().clone() for p in agent.actor.parameters()]
    assert np.isfinite(phase.critic_warmup(agent, batch))
    assert all(torch.equal(a, b) for a,b in zip(actor_before, agent.actor.parameters()))
    assert all(np.isfinite(v) for v in agent.update(batch).values())


def test_legacy_resume_rejects_changed_reward(tmp_path):
    path = tmp_path / "changed.pt"
    torch.save({"legacy_sac_resume_forbidden": True}, path)
    with pytest.raises(ValueError, match="reward contract"):
        restore_micro_checkpoint(None, path)
