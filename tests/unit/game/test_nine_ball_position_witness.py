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
