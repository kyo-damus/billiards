from types import SimpleNamespace as NS

import pytest
import torch

import src.game.nine_ball_break_recovery as br
from src.game.nine_ball_encoding_v3 import NineBallGoal
from src.game.nine_ball_physics_guard import InvalidPhysicalTransition
from src.micro.shot_control import PhysicalShot5D


def result(kind, n=0, winner=None):
    return NS(foul=kind == "foul", illegal_break=kind == "short",
              newly_pocketed=tuple(range(1, n + 1)), rack_winner=winner)


@pytest.mark.parametrize("actor_kind,probe_kind,selected", [
    ("legal", "legal", False), ("short", "legal", True),
    ("foul", "legal", True), ("invalid", "legal", True),
    ("short", "foul", False), ("short", "invalid", False),
])
def test_actor_first_break_recovery(monkeypatch, actor_kind, probe_kind, selected):
    monkeypatch.setattr(br, "reference_angle_deg", lambda *a: 0.0)
    monkeypatch.setattr(br, "BREAK_ACTIONS", ((1, 0, -0.6, 0, 0),))
    actor = PhysicalShot5D(2, 0, 3, 0, 0)
    calls = []

    def simulate(shot):
        calls.append(shot)
        kind = actor_kind if shot == actor else probe_kind
        if kind == "invalid":
            raise InvalidPhysicalTransition("rejected")
        return NS(), result(kind, 1)

    shot, _, outcome, _, report = br.execute_break_with_recovery(
        NS(current_player=0), NineBallGoal("BREAK", 1), actor, simulate)
    assert report["selected"] == selected
    assert report["attempted"] == (actor_kind != "legal")
    assert report["probes"] == int(actor_kind != "legal")
    assert (shot != actor) == selected
    assert len(calls) == (1 if actor_kind == "legal" else 2)
    if selected:
        assert br.break_outcome(outcome) == "legal_with_pot"


def test_invalid_actor_and_all_invalid_probes_raise(monkeypatch):
    monkeypatch.setattr(br, "reference_angle_deg", lambda *a: 0.0)
    monkeypatch.setattr(br, "BREAK_ACTIONS", ((1, 0, -0.6, 0, 0),))
    def simulate(shot):
        raise InvalidPhysicalTransition("native rejected")
    with pytest.raises(InvalidPhysicalTransition, match="native rejected"):
        br.execute_break_with_recovery(NS(current_player=0), NineBallGoal("BREAK", 1),
                                       PhysicalShot5D(2, 0, 3, 0, 0), simulate)


def test_break_grid_bound_and_priority(monkeypatch):
    assert len(br.BREAK_ACTIONS) == 45 == len(set(br.BREAK_ACTIONS))
    monkeypatch.setattr(br, "reference_angle_deg", lambda *a: 0.0)
    monkeypatch.setattr(br, "BREAK_ACTIONS", ((1, 0, -0.6, 0, 0),
                                              (0, 0, -0.6, 0, 0)))
    actor = PhysicalShot5D(2, 0, 3, 0, 0)
    def simulate(shot):
        if shot == actor:
            return NS(), result("short", 1)
        return NS(), result("legal", 2 if shot.speed_m_s < 5 else 1)
    shot, _, _, _, report = br.execute_break_with_recovery(
        NS(current_player=0), NineBallGoal("BREAK", 1), actor, simulate)
    assert shot.speed_m_s == 3.75
    assert report["legal_candidates"] == 2


def test_mcts_uses_recovered_break_plan(monkeypatch):
    import src.game.nine_ball_mcts_v3 as mcts
    from src.game.nine_ball_rules import NineBallContext
    from src.game.nine_ball_agents import ShotPlan

    goal = NineBallGoal("BREAK", 1)
    actor = PhysicalShot5D(2, 0, 3, 0, 0)
    state = NS(current_player=0, ball_in_hand=False, break_shot=True)
    monkeypatch.setattr(br, "reference_angle_deg", lambda *a: 0.0)
    monkeypatch.setattr(br, "BREAK_ACTIONS", ((1, 0, -0.6, 0, 0),))
    monkeypatch.setattr(mcts, "generate_nine_ball_goals", lambda *a, **k: (goal,))

    class Micro:
        device = torch.device("cpu")
        def plan_goal(self, state, goal, context):
            return ShotPlan(1, actor, "break", macro_goal=goal)

    def simulate(*a, shot, **kw):
        r = result("short" if shot == actor else "legal", 1)
        r.next_state = NS(current_player=0, ball_in_hand=False)
        r.next_context = NineBallContext()
        return NS(), r

    monkeypatch.setattr(mcts, "simulate_nine_ball_shot", simulate)
    search = mcts.NineBallMCTS(Micro(), simulator=NS(), rules=NS(wpa_break_rules=True),
                              simulations=1, max_depth=1, learned_break=True,
                              break_recovery=True)
    assert search.search(state) == goal
    assert search.last_plan.shot != actor
    assert search.last_report["chosen_break_execution"]["selected"]
    assert search.last_report["root_visits"] == [1]
