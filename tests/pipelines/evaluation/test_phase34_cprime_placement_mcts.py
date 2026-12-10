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
