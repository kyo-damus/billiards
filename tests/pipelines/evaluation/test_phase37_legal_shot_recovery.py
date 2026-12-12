"""Unit checks for bounded legal-shot recovery, without native FastFiz runs."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.experiments import diagnose_phase37_legal_shot_recovery as diag
from src.micro.shot_control import PhysicalShot5D


def test_local_proposals_are_deterministic_unique_and_bounded():
    baseline = PhysicalShot5D(2.0, 10.0, 15.0, 2.0, -5.0)
    first = diag.local_proposals(baseline, 24)
    assert first == diag.local_proposals(baseline, 24)
    keys = [diag._shot_key(shot) for shot in first]
    assert len(keys) == len(set(keys)) == 24
    assert diag._shot_key(baseline) not in keys
    assert all(0.5 <= shot.speed_m_s <= 3.0 for shot in first)
    assert len(diag.local_proposals(baseline, 3)) == 3


def test_geometry_tries_both_ghost_and_lowest_ball_aim(monkeypatch):
    state = SimpleNamespace(
        ball_positions=np.array([[0.4, 0.3], [0.4, 0.9]]),
        on_table_object_balls=lambda: (3,),
        array_index_for_ball=lambda ball: 0 if ball == 0 else 1,
    )
    monkeypatch.setattr(diag, "direct_pocket_candidates", lambda state, target: (1,))
    monkeypatch.setattr(diag, "reference_angle_deg", lambda state, goal: 45.0)
    baseline = PhysicalShot5D(1.9, 99.0, 15.0, 0.0, 0.0)
    shots = diag.geometry_proposals(state, baseline)
    assert len(shots) == 24
    assert shots[0].azimuth_deg == 45.0
    assert shots[1].azimuth_deg == pytest.approx(90.0)
    assert len(set(map(diag._shot_key, shots))) == len(shots)


def test_native_invalid_is_never_counted_as_legal():
    trials = [
        {"valid": False},
        {"valid": True, "foul": True},
        {"valid": True, "foul": False, "legal_target_pot": True,
         "kept_turn_or_won_rack": True},
    ]
    result = diag._method_summary(trials)
    assert result == {
        "attempts": 3, "native_invalid": 1, "legal_count": 1,
        "has_legal": True, "has_legal_target_pot": True,
        "has_legal_retention": True,
    }
    empty = diag._method_summary([{"valid": False}])
    assert not empty["has_legal"]


def test_sampling_uses_only_guard_fallback_normal_shots(tmp_path):
    def row(player, *, is_break=False, fallback=True, foul=True, kind="DIRECT_ATTACK"):
        return {
            "player": player, "physical": {},
            "state": {"break_shot": is_break, "ball_in_hand": False},
            "rule_context": {"pending_choice": None},
            "chosen_action": {
                "goal_label": kind + "_MCTS_V3",
                "macro_search": {"root_foul_guard_fallback": fallback},
            },
            "rule_result": {"foul": foul},
        }

    for seed in (1, 2):
        (tmp_path / f"seed_{seed}_break_base.json").write_text(json.dumps({
            "match_finished": True, "player_models": ["base", "final"],
            "trajectory": [
                row(0), row(1, kind="SAFETY"), row(0, is_break=True),
                row(1, fallback=False), row(0, foul=False), row(1, kind="PUSH_OUT"),
            ],
        }))
    cases, population = diag._collect_cases(tmp_path, per_side=2, seed=37001)
    assert population == {"base": 2, "final": 2}
    assert len(cases) == 4
    assert {x["kind"] for x in cases} == {"DIRECT_ATTACK", "SAFETY"}
    assert [(x["file"], x["row_index"]) for x in cases] == [
        (x["file"], x["row_index"])
        for x in diag._collect_cases(tmp_path, 2, 37001)[0]
    ]
    with pytest.raises(ValueError, match="eligible"):
        diag._collect_cases(tmp_path, 3, 37001)
