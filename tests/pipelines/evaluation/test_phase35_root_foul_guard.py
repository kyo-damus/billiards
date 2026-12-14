"""Pure, CPU-only audit tests for Phase35 root foul guard paired comparisons."""
import json
from pathlib import Path

import pytest

import scripts.experiments.eval_phase35_root_foul_guard as runner


def _fake_report(guard):
    return {
        "root_foul_guard": guard,
        "root_foul_guard_applied": guard,
        "root_foul_guard_fallback": False,
        "root_invalid_reasons": [None, None, "not executable"],
        "root_visits": [9, 4, 0],
        "root_empirical_q": [0.6, 0.3, 0.0],
        "root_priors": [0.5, 0.4, 0.1],
        "root_observed_foul": [True, False, None],
        "chosen_index": 1 if guard else 0,
    }


def test_reference_choice_respects_original_visits_q_prior():
    assert runner._reference_choice(_fake_report(True)) == 0
    report = _fake_report(True)
    report["root_visits"] = [5, 5, 0]
    assert runner._reference_choice(report) == 0
    report["root_empirical_q"] = [0.2, 0.3, 0]
    assert runner._reference_choice(report) == 1
    report["root_invalid_reasons"] = ["native_invalid"] * 3
    assert runner._reference_choice(report) is None


def test_physical_shot_counts_guard_avoided_foul_without_inflating_wins(tmp_path):
    trajectories = [
        {
            "player": 0,
            "cue_placement": [0.8, 1.0],
            "physical": {},
            "chosen_action": {
                "target_ball": 2,
                "macro_search": _fake_report(True),
            },
            "rule_result": {
                "foul": False,
                "foul_reasons": [],
                "newly_pocketed": [2],
            },
        },
        {
            "player": 1,
            "cue_placement": None,
            "physical": {},
            "chosen_action": {
                "target_ball": 2,
                "macro_search": _fake_report(False),
            },
            "rule_result": {
                "foul": True,
                "foul_reasons": ["cue_scratch", "wrong_ball_first"],
                "newly_pocketed": [],
            },
        },
    ]
    file = tmp_path / "seed_2_break_base.json"
    file.write_text(json.dumps({
        "player_models": ["final", "base"],
        "trajectory": trajectories,
    }))
    stats = runner._shot_outcomes(tmp_path)
    assert stats["final"]["shots"] == 1
    assert stats["final"]["fouls"] == 0
    assert stats["final"]["legal_target_pots"] == 1
    assert stats["final"]["ball_in_hand_shots"] == 1
    assert stats["final"]["root_guard_changed_decision"] == 1
    assert stats["final"]["root_guard_prevented_immediate_foul"] == 1
    assert stats["base"]["shots"] == 1
    assert stats["base"]["fouls"] == 1
    assert stats["base"]["cue_scratches"] == 1
    assert stats["base"]["wrong_ball_first"] == 1
    assert stats["base"]["root_guard_changed_decision"] == 0


def test_checkpoint_and_placement_isolation(monkeypatch):
    c = {"micro": {"sha256": "m"}, "policy": {"sha256": "p"},
         "state_v": {"sha256": "c"}}
    variants = {"C": c}
    monkeypatch.setattr(runner, "_checkpoint_info", lambda path, **kw: {
        "path": str(path), "sha256": kw["expected_sha256"],
    })
    monkeypatch.setattr(runner, "_git_commit", lambda: "test")
    training = {
        "source_git_commit": "original",
        "settings": {
            "race_to": 9, "break_policy": "alternate", "mcts_simulations": 24,
            "mcts_max_depth": 2, "mcts_c_puct": 1.5, "gamma": 1.0,
            "mcts_root_min_visits": 1, "max_shots_per_rack": 80,
        },
    }
    from types import SimpleNamespace
    base = dict(
        cprime_value_checkpoint=Path("/fake/cprime.pt"),
        training_manifest=Path("manifest.json"),
        pairs=2, start_seed=1730000, device="cpu",
    )
    g = runner._make_configuration(
        SimpleNamespace(comparison="guard_only", **base), training, variants,
        {"path": "split.json", "sha256": "split"}
    )
    assert g["checkpoints"]["base"] == g["checkpoints"]["final"]
    assert g["agent_modes"]["base"]["cue_placement_mode"] == "geometry"
    assert g["agent_modes"]["base"]["root_foul_guard"] is False
    assert g["agent_modes"]["final"]["root_foul_guard"] is True

    r = runner._make_configuration(
        SimpleNamespace(comparison="recovery_vs_C", **base), training, variants,
        {"path": "split.json", "sha256": "split"}
    )
    assert r["checkpoints"]["base"]["state_v"] != r["checkpoints"]["final"]["state_v"]
    assert r["agent_modes"]["base"]["cue_placement_mode"] == "legacy"
    assert r["agent_modes"]["final"]["cue_placement_mode"] == "geometry"

    v = runner._make_configuration(
        SimpleNamespace(comparison="value_only_guarded", **base), training, variants,
        {"path": "split.json", "sha256": "split"}
    )
    assert v["checkpoints"]["base"]["micro"] == v["checkpoints"]["final"]["micro"]
    assert v["checkpoints"]["base"]["policy"] == v["checkpoints"]["final"]["policy"]
    assert v["checkpoints"]["base"]["state_v"] != v["checkpoints"]["final"]["state_v"]
    assert v["agent_modes"]["base"] == v["agent_modes"]["final"]
    assert v["agent_modes"]["final"] == {
        "cue_placement_mode": "geometry", "root_foul_guard": True,
    }

    k = runner._make_configuration(
        SimpleNamespace(comparison="kick_recovery_only", **base), training, variants,
        {"path": "split.json", "sha256": "split"}
    )
    assert k["checkpoints"]["base"] == k["checkpoints"]["final"] == c
    assert k["agent_modes"]["base"] == {
        "cue_placement_mode": "geometry", "root_foul_guard": True,
        "kick_recovery": False,
    }
    assert k["agent_modes"]["final"] == dict(k["agent_modes"]["base"], kick_recovery=True)
    assert k["comparison"] == "phase38_kick_recovery_only"

    training["settings"]["outcome_position"] = True
    w = runner._make_configuration(
        SimpleNamespace(comparison="position_witness_only", **base), training, variants,
        {"path": "split.json", "sha256": "split"},
    )
    assert w["checkpoints"]["base"] == w["checkpoints"]["final"] == c
    assert w["agent_modes"]["base"]["kick_recovery"] is True
    assert w["agent_modes"]["base"]["position_witness_fallback"] is False
    assert w["agent_modes"]["final"] == dict(w["agent_modes"]["base"], position_witness_fallback=True)
    assert w["comparison"] == "phase39_position_witness_only"

    training["settings"]["learned_break"] = True
    b = runner._make_configuration(
        SimpleNamespace(comparison="break_recovery_only", **base), training, variants,
        {"path": "split.json", "sha256": "split"},
    )
    assert b["checkpoints"]["base"] == b["checkpoints"]["final"] == c
    assert b["agent_modes"]["base"]["position_witness_fallback"] is True
    assert b["agent_modes"]["base"]["kick_recovery"] is True
    assert b["agent_modes"]["base"]["break_recovery"] is False
    assert b["agent_modes"]["final"] == dict(b["agent_modes"]["base"], break_recovery=True)
    assert b["comparison"] == "phase40_break_recovery_only"


def test_invalid_comparison_refused_without_side_effects():
    from types import SimpleNamespace
    with pytest.raises(ValueError, match="comparison"):
        runner.evaluate(SimpleNamespace(comparison="wrong"))
