"""Focused, GPU-free tests for opt-in ball-in-hand placement and pairing."""
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.experiments import eval_phase34_cue_placement as runner
from src.game.nine_ball_agents import GeometryNineBallAgent
from src.game.nine_ball_cue_placement_experiment import geometry_placement_ranking
from src.game.nine_ball_mcts_v3 import NineBallMCTS, SearchNode
from src.game.nine_ball_mcts_agent import NineBallMCTSAgent
from src.game.nine_ball_rules import NineBallContext
from src.game.nine_ball_session import (
    NineBallRackSession, create_nine_ball_rack, place_first_legal_cue_ball,
)


class FakePhysics:
    def restore(self, state):
        self.state = state


@pytest.fixture
def stub_agent(monkeypatch):
    # No learned checkpoints required to exercise placement ordering.
    from src.game import nine_ball_mcts_agent as module
    def fake_init(self, *args, **kwargs):
        self.macro_policy = None
        self.device = torch.device("cpu")
    monkeypatch.setattr(module.NineBallMicroSACAgent, "__init__", fake_init)
    monkeypatch.setattr(module, "NineBallMCTS", lambda *a, **k: SimpleNamespace())
    return NineBallMCTSAgent


def test_default_placement_is_exactly_legacy(stub_agent):
    state = replace(create_nine_ball_rack(breaker=0, seed=320), ball_in_hand=True)
    agent = stub_agent("unused")
    assert agent.cue_placement_mode == "legacy"
    assert agent.cue_placement_candidates(state) == GeometryNineBallAgent().cue_placement_candidates(state)


def test_geometry_only_reorders_candidates_and_keeps_fallback(stub_agent):
    state = replace(create_nine_ball_rack(breaker=0, seed=320), ball_in_hand=True)
    original_positions = state.ball_positions.copy()
    legacy = stub_agent("unused", cue_placement_mode="legacy").cue_placement_candidates(state)
    geometry = stub_agent("unused", cue_placement_mode="geometry").cue_placement_candidates(state)
    ranked = geometry_placement_ranking(state, legacy)
    assert geometry[:len(ranked)] == tuple(tuple(x["xy"]) for x in ranked)
    assert len(geometry) == len(legacy)
    assert set(geometry) == set(legacy)
    assert (state.ball_positions == original_positions).all()


def test_invalid_mode_is_rejected_before_loading_checkpoint(stub_agent):
    with pytest.raises(ValueError, match="cue_placement_mode"):
        stub_agent("unused", cue_placement_mode="oracle")


def test_mcts_and_live_session_place_identically(stub_agent):
    state = replace(create_nine_ball_rack(breaker=0, seed=325), ball_in_hand=True)
    for mode in ("legacy", "geometry"):
        agent = stub_agent("unused", cue_placement_mode=mode)
        live = NineBallRackSession(FakePhysics(), state)
        live_xy = place_first_legal_cue_ball(live, agent.cue_placement_candidates(state))
        search = NineBallMCTS(agent, simulator=FakePhysics(), simulations=1)
        node = SearchNode(state, NineBallContext())
        search._prepare(node)
        assert tuple(node.state.ball_positions[0]) == pytest.approx(live_xy, abs=1e-6)
        assert not node.state.ball_in_hand
        assert state.ball_in_hand


def test_bih_metrics_count_only_shots_actually_placed(tmp_path):
    record = {
        "player_models": ["base", "final"],
        "trajectory": [
            {"player": 1, "cue_placement": [0.2, 0.4],
             "physical": {}, "chosen_action": {"target_ball": 2},
             "rule_result": {"foul": False, "newly_pocketed": [2], "turn_changed": False}},
            {"player": 0, "cue_placement": [0.3, 0.5],
             "physical": {}, "chosen_action": {"target_ball": 2},
             "rule_result": {"foul": True, "newly_pocketed": [], "turn_changed": True}},
            {"player": 0, "cue_placement": None,
             "physical": {}, "chosen_action": {"target_ball": 2},
             "rule_result": {"foul": False, "newly_pocketed": [], "turn_changed": True}},
        ],
    }
    (tmp_path / "seed_1_break_base.json").write_text(json.dumps(record))
    stats = runner._ball_in_hand_outcomes(tmp_path)
    assert stats["final"] == {
        "shots": 1, "fouls": 0, "legal_target_pots": 1, "turn_or_rack_retained": 1,
    }
    assert stats["base"] == {
        "shots": 1, "fouls": 1, "legal_target_pots": 0, "turn_or_rack_retained": 0,
    }
