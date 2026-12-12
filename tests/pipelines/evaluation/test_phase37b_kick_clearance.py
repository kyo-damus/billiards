import numpy as np
import pytest
from types import SimpleNamespace

from scripts.experiments.diagnose_phase37b_kick_clearance import (
    one_rail_paths, kick_proposals, clearance_proposals, _summary,
)
from scripts.experiments.diagnose_phase37_legal_shot_recovery import (
    _shot_key, _method_summary,
)
from src.micro.shot_control import PhysicalShot5D


def test_reflected_paths_equal_incidence_and_reflection():
    cue = np.array([0.4, 0.5])
    target = np.array([0.7, 1.5])
    paths = one_rail_paths(cue, target)
    assert len(paths) == 4
    for axis, wall, bounce, heading, length in paths:
        assert bounce[axis] == pytest.approx(wall)
        a, b = bounce - cue, target - bounce
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        a[axis] *= -1
        assert a == pytest.approx(b)


def test_kick_proposals_are_unique_and_bounded():
    state = SimpleNamespace(
        ball_positions=np.array([[0.4, 0.5], [0.7, 1.5], [0.5, 1.0]]),
        on_table_object_balls=lambda: (1, 2),
        array_index_for_ball=lambda n: n,
    )
    baseline = PhysicalShot5D(2, 90, 3, 0, 0)
    shots = kick_proposals(state, baseline, 24)
    assert len(shots) == 24
    assert shots == kick_proposals(state, baseline, 24)
    assert len(set(map(_shot_key, shots))) == 24


def test_clearance_only_retries_identified_cue_stick_errors():
    shot = PhysicalShot5D(1.5, 45, 3, 0, 0)
    bad = {"valid": False, "shot": shot.to_fastfiz_kwargs(),
           "error": "native precondition=128, placement=0; no physical shot was executed"}
    other = dict(bad, error="native precondition=64, placement=0; no physical shot was executed")
    previous = {"methods": {"geometry": {"trials": [bad, other]},
                            "micro_local": {"trials": []}}}
    got = clearance_proposals(previous, PhysicalShot5D(2, 90, 3, 0, 0))
    assert len(got) == 4
    assert {s.elevation_deg for s in got} == {20, 35, 50, 69}
    assert all(s.azimuth_deg == 45 for s in got)


def test_union_counts_only_legal_and_verified_kick():
    valid = {"valid": True, "foul": False, "actual_kick": True,
             "legal_target_pot": False, "kept_turn_or_won_rack": False}
    empty = {"trials": [], "summary": _method_summary([])}
    kick = {"trials": [valid], "summary": _method_summary([valid])}
    rows = [
        {"previous_legal": True, "direct_center_path_blocked": False,
         "clearance": empty, "kick": kick},
        {"previous_legal": False, "direct_center_path_blocked": True,
         "clearance": empty, "kick": kick},
        {"previous_legal": False, "direct_center_path_blocked": True,
         "clearance": empty, "kick": empty},
    ]
    result = _summary(rows)
    assert result["union_legal"] == 2
    assert result["newly_recovered"] == 1
    assert result["still_unresolved"] == 1
    assert result["boards_with_legal_verified_kick"] == 2
