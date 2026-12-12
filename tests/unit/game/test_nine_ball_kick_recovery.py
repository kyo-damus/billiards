"""GPU-free checks of Phase38 opt-in root recovery and physical event checks."""
from types import SimpleNamespace as NS

import pytest

import src.game.nine_ball_kick_recovery as kick
import src.game.nine_ball_mcts_v3 as mcts
from src.game.nine_ball_encoding_v3 import NineBallGoal
from src.game.nine_ball_rules import NineBallContext
from src.micro.shot_control import PhysicalShot5D
import torch


def event(kind, time, ball1, ball2=None):
    return NS(kind=kind, time_s=time, ball1=ball1, ball2=ball2)


def test_verified_kick_requires_cue_rail_before_first_object_contact():
    hit = event("BALL_COLLISION", 2, 0, 1)
    assert kick.verified_kick(NS(events=[event("RAIL_COLLISION", 1, 0), hit]))
    assert not kick.verified_kick(NS(events=[hit, event("RAIL_COLLISION", 3, 0)]))
    assert not kick.verified_kick(NS(events=[event("RAIL_COLLISION", 1, 2), hit]))
    assert not kick.verified_kick(NS(events=[event("RAIL_COLLISION", 1, 0)]))


def test_generator_keeps_only_physically_legal_verified_kicks(monkeypatch):
    shots = [PhysicalShot5D(2.5, angle, 3, 0, 0) for angle in (10, 20, 30, 40)]
    monkeypatch.setattr(kick, "kick_proposals", lambda *a: shots)
    state = NS(current_player=0, on_table_object_balls=lambda: (1, 9))

    def simulate(*a, shot, **kw):
        if shot.azimuth_deg == 40:
            raise kick.InvalidPhysicalTransition("native rejected")
        rail = 1 if shot.azimuth_deg != 20 else 3
        physical = NS(events=[event("RAIL_COLLISION", rail, 0),
                              event("BALL_COLLISION", 2, 0, 1)])
        return physical, NS(foul=shot.azimuth_deg == 30, rack_winner=None,
                            newly_pocketed=(), turn_changed=True)

    monkeypatch.setattr(kick, "simulate_nine_ball_shot", simulate)
    goals, report = kick.legal_kick_goals(None, None, state, None)
    assert len(goals) == 1
    assert goals[0].explicit_shot == shots[0]
    assert report == {"probes": 4, "invalid": 1, "legal_verified": 1, "candidates": 1}


@pytest.mark.parametrize("enabled,ordinary_legal,is_break,available,expected", [
    (False, False, False, True, False),
    (True, True, False, True, False),
    (True, False, True, True, False),
    (True, False, False, False, False),
    (True, False, False, True, True),
])
def test_root_recovery_runs_only_for_guard_fallback(
    monkeypatch, enabled, ordinary_legal, is_break, available, expected,
):
    original = NineBallGoal("DIRECT_ATTACK", 1, 0)
    recovered = NineBallGoal("SAFETY", 1, explicit_shot=PhysicalShot5D(2.5, 45, 3, 0, 0))
    root = NS(current_player=0, ball_in_hand=False, break_shot=is_break)
    calls = []
    monkeypatch.setattr(mcts, "generate_nine_ball_goals", lambda *a, **k: (original,))

    class Micro:
        device = torch.device("cpu")
        def plan_goal(self, state, goal, context):
            return NS(target_ball=1, shot=goal.explicit_shot or PhysicalShot5D(2, 0, 3, 0, 0))

    def simulate(*a, shot, **kw):
        foul = shot.azimuth_deg == 0 and not ordinary_legal
        physical = NS(events=[
            event("RAIL_COLLISION", 1, 0), event("BALL_COLLISION", 2, 0, 1),
        ])
        return physical, NS(foul=foul, foul_reasons=("wrong_ball_first",) if foul else (),
                            next_state=root, next_context=NineBallContext(),
                            rack_winner=1 if foul else 0)

    def propose(*a, **kw):
        calls.append(True)
        return ((recovered,) if available else ()), {
            "probes": 1, "invalid": 0,
            "legal_verified": int(available), "candidates": int(available),
        }

    monkeypatch.setattr(mcts, "simulate_nine_ball_shot", simulate)
    monkeypatch.setattr(kick, "legal_kick_goals", propose)
    search = mcts.NineBallMCTS(Micro(), simulator=NS(), rules=NS(),
                              simulations=2, max_depth=1,
                              root_foul_guard=True, kick_recovery=enabled)
    assert search.search(root) == (recovered if expected else original)
    assert bool(calls) == (enabled and not ordinary_legal and not is_break)
    report = search.last_report
    assert report["kick_recovery"]["selected"] == expected
    assert sum(report["root_visits"]) == 2
    assert report["root_foul_guard_fallback"] == (not ordinary_legal and not expected)
    if expected:
        assert report["root_prior_source"] == "uniform_verified_kicks"
        assert report["root_observed_foul"] == [False]
        assert search.last_plan.shot == recovered.explicit_shot
