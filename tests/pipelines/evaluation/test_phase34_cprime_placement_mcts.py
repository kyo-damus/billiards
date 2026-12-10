"""Unit checks for targeted C-prime same-state placement MCTS replay."""
import pytest

from scripts.experiments.diagnose_phase34_cprime_placement_mcts import (
    _is_scratch, _select_cases, _summarize,
)


def test_reject_missing_and_duplicate_seed_rows():
    cases = [{"match_seed": 12, "row_index": 3}]
    assert _select_cases(cases, ("12:3",)) == cases
    with pytest.raises(ValueError, match="Missing"):
        _select_cases(cases, ("12:4",))
    with pytest.raises(ValueError, match="unique"):
        _select_cases(cases, ("12:3", "12:3"))
    with pytest.raises(ValueError, match="Invalid"):
        _select_cases(cases, ("12:x",))


def test_scratch_is_foul_and_reason_not_generic_foul():
    assert _is_scratch({"foul": True, "foul_reasons": ["cue_scratch"]})
    assert not _is_scratch({"foul": True, "foul_reasons": ["wrong_ball_first"]})
    assert not _is_scratch({"foul": False, "foul_reasons": ["cue_scratch"]})


def test_summary_counts_changes_using_real_outcomes():
    def board(label, changed, old, new):
        return {
            "board": label,
            "comparison": {"chosen_different": changed},
            "legacy": {"physical": {"valid": True, "metrics": {
                "foul": bool(old), "foul_reasons": list(old),
            }}},
            "geometry": {"physical": {"valid": True, "metrics": {
                "foul": bool(new), "foul_reasons": list(new),
            }}},
        }
    rows = [
        board("1:1", True, ["cue_scratch"], []),
        board("2:2", False, ["cue_scratch"], ["cue_scratch"]),
    ]
    report = _summarize(rows, [], ["1:1", "2:2"])
    assert report["compared_boards"] == 2
    assert report["legacy_scratch"] == 2
    assert report["geometry_scratch"] == 1
    assert report["scratch_avoided_by_geometry"] == 1
    assert report["chosen_goal_different"] == 1



def test_root_candidate_audit_does_not_guess_unvisited_physics(monkeypatch):
    from types import SimpleNamespace
    from src.game.nine_ball_encoding_v3 import NineBallGoal
    from scripts.experiments.diagnose_phase34_cprime_placement_mcts import (
        _audit_root_candidates,
    )
    import scripts.experiments.diagnose_phase31_two_ply_values as old

    goals = [NineBallGoal("DIRECT_ATTACK", 2, 3), NineBallGoal("SAFETY", 2)]
    edges = [
        SimpleNamespace(goal=goals[0], visits=4, q=0.6, prior=0.4,
                        invalid_reason=None, plan=object()),
        SimpleNamespace(goal=goals[1], visits=0, q=0.0, prior=0.6,
                        invalid_reason=None, plan=None),
    ]
    calls = []
    def fake_analyze(searcher, simulator, rules, state, context, player, encoded):
        calls.append(encoded)
        return {
            "first_physics": {"available": True, "foul": True,
                              "foul_reasons": ["cue_scratch"]},
            "first_successor_value": {"available": True, "root_value": 0.1},
            "visited_second_step_responses": [],
        }
    monkeypatch.setattr(old, "analyze_edge", fake_analyze)
    state = SimpleNamespace(current_player=0)
    agent = SimpleNamespace(searcher=SimpleNamespace(
        last_root=SimpleNamespace(edges=edges),
    ))
    got = _audit_root_candidates(agent, object(), object(), state, object())
    assert len(calls) == 1
    assert got[0]["first_physics"]["foul_reasons"] == ["cue_scratch"]
    assert got[0]["first_successor_value"]["root_value"] == 0.1
    assert got[1]["first_physics"]["available"] is False
    assert got[1]["first_physics"]["reason"] == "not_visited_or_not_planned"
