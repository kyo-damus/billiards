from types import SimpleNamespace as NS
import numpy as np
import pytest

from src.game.nine_ball_encoding_v3 import NineBallGoal
from src.game.nine_ball_position import execute_position_with_witness
from src.game.nine_ball_physics_guard import InvalidPhysicalTransition
from src.micro.shot_control import PhysicalShot5D


@pytest.mark.parametrize("actor_result,witness_result,expected", [
    ("success", "success", "actor"), ("miss", "success", "witness"),
    ("invalid", "success", "witness"), ("miss", "miss", "actor"),
    ("invalid", "invalid", "error"), ("foul", "success", "witness"),
])
def test_actor_first_witness_replay(actor_result, witness_result, expected):
    goal = NineBallGoal("POSITION_ATTACK", 1, 2, (0.5, 1.0), 0.1)
    state = NS(on_table_object_balls=lambda: (1, 2),
               array_index_for_ball=lambda n: n)
    actor = PhysicalShot5D(2, 0, 3, 0, 0)
    witness = PhysicalShot5D(2, 10, 3, 0, 0)
    calls = []

    def simulate(shot):
        calls.append(shot)
        result = actor_result if shot == actor else witness_result
        if result == "invalid":
            raise InvalidPhysicalTransition("rejected")
        after = NS(ball_positions=np.array([[0.5, 1.0], [0, 0], [0.7, 1.0]]),
                   is_pocketed=lambda n: False)
        return NS(pocket_indices=[-1, 2 if result != "miss" else -1, -1]), NS(
            foul=result == "foul", turn_changed=False, rack_winner=None, next_state=after)

    if expected == "error":
        with pytest.raises(InvalidPhysicalTransition):
            execute_position_with_witness(state, goal, actor, witness, simulate)
    else:
        shot, _, _, _, report = execute_position_with_witness(
            state, goal, actor, witness, simulate)
        assert shot == (witness if expected == "witness" else actor)
        assert report["witness_selected"] == (expected == "witness")
        assert report["actor_success"] == (actor_result == "success")
    assert calls == ([actor] if actor_result == "success" else [actor, witness])


@pytest.mark.parametrize("enabled", [False, True])
def test_mcts_preserves_macro_goal_and_executes_selected_physical_shot(monkeypatch, enabled):
    import torch
    import src.game.nine_ball_mcts_v3 as mcts
    from src.game.nine_ball_rules import NineBallContext
    from src.game.nine_ball_agents import ShotPlan

    goal = NineBallGoal("POSITION_ATTACK", 1, 2, (0.5, 1.0), 0.1)
    actor = PhysicalShot5D(2, 0, 3, 0, 0)
    witness = PhysicalShot5D(2, 10, 3, 0, 0)
    root = NS(current_player=0, ball_in_hand=False, break_shot=False,
              on_table_object_balls=lambda: (1, 2), array_index_for_ball=lambda n: n)
    after = NS(current_player=0, ball_in_hand=False,
               ball_positions=np.array([[0.5, 1.0], [0, 0], [0.7, 1.0]]),
               is_pocketed=lambda n: False)
    calls = []

    def generate(*a, witnesses=None, **kw):
        if witnesses is not None:
            witnesses[goal] = witness
        return (goal,)

    class Micro:
        device = torch.device("cpu")
        def plan_goal(self, state, g, context):
            assert g == goal
            return ShotPlan(1, actor, "actor", target_pocket=2, macro_goal=g)

    def simulate(*a, shot, **kw):
        calls.append(shot)
        return NS(pocket_indices=[-1, 2 if shot == witness else -1, -1]), NS(
            foul=False, turn_changed=False, rack_winner=None, next_state=after,
            next_context=NineBallContext())

    monkeypatch.setattr(mcts, "generate_outcome_position_goals", generate)
    monkeypatch.setattr(mcts, "simulate_nine_ball_shot", simulate)
    search = mcts.NineBallMCTS(Micro(), simulator=NS(), rules=NS(), simulations=1,
                              max_depth=1, outcome_position=True,
                              position_witness_fallback=enabled)
    assert search.search(root) == goal
    assert search.last_plan.macro_goal == goal
    assert search.last_plan.shot == (witness if enabled else actor)
    assert search.last_report["root_visits"] == [1]
    assert search.last_report["chosen_position_execution"]["success"] == enabled
    assert calls == ([actor, witness] if enabled else [actor])
