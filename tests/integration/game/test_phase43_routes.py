"""Use a real Phase43 native build for all route and target contracts."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from scripts.build_nine_ball_mcts_visit_dataset_v3 import read_root
from scripts.collect_nine_ball_self_play import rack_state_json, rule_context_json
from scripts.phase43 import check_eval, parse_args
from src.env.multi_ball_fastfiz import MultiBallFastFizSimulator
from src.game.match import MatchPosition
from src.game.nine_ball_encoding_v3 import (
    encode_goal_v3,
    encode_macro_state,
)
from src.game.nine_ball_mcts_v3 import SearchNode
from src.game.nine_ball_physics_guard import simulate_nine_ball_shot
from src.game.nine_ball_rack_split import ALL_ORDERS
from src.game.nine_ball_rules import NineBallContext, NineBallRules
from src.game.nine_ball_session import create_nine_ball_rack
from src.game.route_v4.chen import SHAPE, Chen, ChenCNN, render, train_batch
from src.game.route_v4.experiment import partition, summarize
from src.game.route_v4.learning import Replay, Trainer, binary, examples
from src.game.route_v4.models import VERSION, Model, ModelSize
from src.game.route_v4.opponents import Greedy, PickPocket
from src.game.route_v4.outcomes import invalid, label
from src.game.route_v4.paths import (
    MAX_RAILS,
    encode_aim,
    geometric_aims,
    matched,
    paths,
    rail_prefix,
)
from src.game.route_v4.search import (
    RouteAgent,
    SearchConfig,
    decode,
    probe_action,
    teacher,
)


@pytest.fixture
def board():
    s = create_nine_ball_rack(breaker=0, seed=45)
    pockets = np.zeros_like(s.ball_pocket_indices)
    pockets[[0, 1, 9]] = -1
    pos = np.zeros_like(s.ball_positions)
    pos[[0, 1, 9]] = np.random.default_rng(0).uniform([0.12, 0.12], [0.99, 2.1], (3, 2))
    return replace(s, ball_pocket_indices=pockets, ball_positions=pos, break_shot=False)


@pytest.fixture
def net():
    torch.manual_seed(43)
    return Model(ModelSize(32, 1, 16, 16, 16, 16))


@pytest.mark.parametrize(
    "pocket,rails,j",
    [(0, (), 1), (0, ("SE",), 6), (0, ("SE", "S"), 8), (5, ("SE", "S", "SW"), 8)],
)
def test_same_board_native_direct_and_kicks(board, pocket, rails, j):
    goal = next(
        g
        for g in geometric_aims(board, 3, 2)
        if g.path.rails == rails and g.target_pocket == pocket
    )
    sim = MultiBallFastFizSimulator(board.config)
    p, r = simulate_nine_ball_shot(
        sim,
        NineBallRules(),
        board,
        NineBallContext(),
        target_ball=1,
        shot=decode(goal, probe_action(goal, j)),
    )
    assert not r.foul and p.first_contact_ball == 1 and matched(goal, p)
    assert rail_prefix(p.events) == rails
    assert label(board, goal, p, r)["aux"][:3] == [1, 0, 1]
    if len(rails) > 1:
        assert not matched(replace(goal, path=replace(goal.path, rails=rails[::-1])), p)
    sim.restore(board)
    assert not sim.native.get_last_rail_ids()


def test_geometry_all_segments_and_depth_limit(board):
    assert all(not g.path.rails for g in geometric_aims(board, 0))
    ps = list(paths((0.23, 0.6), (0.9, 1.3), MAX_RAILS))
    assert set(range(MAX_RAILS + 1)) == {len(p.rails) for p in ps}
    for p in ps:
        assert len(p.points) == len(p.rails) + 2
        assert sum(
            math.dist(a, b) for a, b in zip(p.points, p.points[1:])
        ) == pytest.approx(p.length)
    with pytest.raises(ValueError):
        list(paths((0.23, 0.6), (0.9, 1.3), MAX_RAILS + 1))
    with pytest.raises(ValueError):
        SearchConfig(max_rails=-1)


def test_blocked_approach_keeps_indirect_options(board):
    g = next(g for g in geometric_aims(board, 0) if g.target_pocket == 0)
    pos = board.ball_positions.copy()
    pos[9] = np.mean(g.path.points, axis=0)
    goals = [
        g
        for g in geometric_aims(replace(board, ball_positions=pos), 3, 2)
        if g.target_pocket == 0
    ]
    assert goals and all(g.path.rails for g in goals)


def test_contact_order_strict_and_missing_ids_fail():
    events = [
        dict(kind="BALL_COLLISION", ball1=1, ball2=0, time_s=2),
        dict(kind="RAIL_COLLISION", ball1=0, rail="S", time_s=2),
        dict(kind="RAIL_COLLISION", ball1=2, rail="N", time_s=0.5),
        dict(kind="RAIL_COLLISION", ball1=0, rail="NW", time_s=1),
    ]
    assert rail_prefix(events) == ("NW",)
    del events[-1]["rail"]
    with pytest.raises(RuntimeError):
        rail_prefix(events)


def test_guard_reconciles_training_without_overwriting_raw_votes(board):
    goals = [encode_goal_v3(g).tolist() for g in geometric_aims(board, 0)[:2]]
    report = dict(
        root_visits=[6, 2],
        chosen_index=1,
        root_foul_guard=True,
        root_observed_foul=[True, False],
        root_foul_guard_applied=True,
        root_invalid_reasons=[None, None],
        simulations=8,
        root_priors=[0.5, 0.5],
        goal_v3=goals,
        root_candidates=2,
    )
    row = dict(
        state=rack_state_json(board),
        player=board.current_player,
        rule_context=rule_context_json(NineBallContext()),
        chosen_action=dict(goal_v3=goals[1], macro_search=report),
    )
    assert teacher(report) == [0.0, 1.0]
    assert read_root(row)[2].tolist() == [0, 2]
    assert report["root_visits"] == [6, 2]
    report["route_version"] = VERSION
    with pytest.raises(ValueError):
        read_root(row)
    report["chosen_index"] = 0
    with pytest.raises(ValueError):
        teacher(report)


def test_invalid_has_only_executability_gradients():
    row = invalid()
    assert row["reward"] is None
    v = torch.zeros(7, requires_grad=True)
    binary(v, torch.tensor(row["aux"], dtype=torch.float32)).backward()
    assert v.grad[0] > 0 and not v.grad[1:].any()


def test_all_tactics_use_same_path_axis_in_expansions(board, net):
    agent = RouteAgent(net, SearchConfig(probes=1), None)
    node = SearchNode(
        board, NineBallContext(), match_position=MatchPosition(9, (4, 6), 1)
    )
    agent.tree._expand(node)
    for kind in ("SAFETY", "DIRECT_ATTACK", "POSITION_ATTACK"):
        choices = [e.goal for e in node.edges if e.goal.kind == kind]
        assert any(not g.path.rails for g in choices)
        assert any(len(g.path.rails) >= 2 for g in choices)
    assert sum(e.prior for e in node.edges) == pytest.approx(1.0)
    for e in node.edges:
        assert e.position_witness is None
    assert len({tuple(encode_aim(e.goal)) for e in node.edges}) == len(node.edges)


def test_macro_incomplete_mask_micro_update_frozen_base_and_break(board, net):
    trainer = Trainer(net)
    g = geometric_aims(board, 0)[0]
    y = encode_aim(g)
    x = encode_macro_state(board, NineBallContext(), MatchPosition(9, (0, 0), 0))
    m = trainer.macro([(x, y[None], [1], [1.0], 0, None, np.full((1, 7), -1))])
    assert m["selected_q"] == m["value"] == m["risk"] == 0.0
    before = {k: v.clone() for k, v in net.state_dict().items()}
    replay = Replay(4, 2)
    for _ in range(10):
        replay.add(
            ("DIRECT_ATTACK", 0, 1),
            (np.r_[x[:72], y], np.zeros(5), 1.0, np.array([1, 0, 1, 0, 0, 0, 1]), 1),
        )
    assert len(next(iter(replay.data.values()))) == 2
    assert all(np.isfinite(v) for v in trainer.micro(replay.sample(4)).values())
    changed = [k for k, v in net.state_dict().items() if not torch.equal(v, before[k])]
    assert any(k.startswith("actor.head") for k in changed)
    assert not any(k.startswith(("breaker.", "actor.base.")) for k in changed)
    assert Model.unpack(net.pack()).size == net.size
    with pytest.raises(ValueError):
        Model.unpack({"kind": "legacy"})


def test_chen_separate_td_bc_and_no_external_weights(board, net):
    goals = geometric_aims(board, 2)
    assert render(board, goals).shape == (len(goals), *SHAPE)
    cnn = ChenCNN()
    a = Chen(net.breaker, 2, 43, cnn, cap=3, patience=2, breadth=2, train=True)
    plan = a.choose_match_shot(board, NineBallContext(), None)
    assert 1 <= plan.macro_search["visits"] <= 3
    opt = torch.optim.Adam(cnn.parameters(), lr=1.0e-4)
    values = train_batch(cnn, opt, [plan.macro_search])
    assert (
        set(values) == {"td", "imitation"} and np.isfinite(list(values.values())).all()
    )
    assert not any(p.grad is not None for p in net.parameters())


def test_pickpocket_looks_ahead_and_greedy_reuses_actor(board, net, monkeypatch):
    a = PickPocket(net.breaker, 2, 43, samples=1, breadth=2, replies=1)
    depths = []
    orig = a.best

    def watch(s, c, rng, depth):
        depths.append(depth)
        return orig(s, c, rng, depth)

    monkeypatch.setattr(a, "best", watch)
    plan = a.choose_match_shot(board, NineBallContext(), None)
    assert plan.shot is not None and depths[0] == 1 and 0 in depths
    assert Greedy(net).actor is net.actor


def test_layout_partition_and_overlap_guard(tmp_path):
    import json

    p = tmp_path / "layout.json"
    p.write_text(
        json.dumps(
            dict(
                kind="nine_ball_rack_order_split_v1", evaluation_orders=ALL_ORDERS[:32]
            )
        )
    )
    dev, test = partition(p, "dev"), partition(p, "test")
    assert set(dev.evaluation).isdisjoint(test.evaluation)
    assert set(test.evaluation).isdisjoint(test.training)
    args = parse_args(["evaluate", "--out", str(tmp_path), "--proposal", "model.pt"])
    pack = dict(
        kind=VERSION,
        meta=dict(
            split=test.sha256,
            race_to=9,
            max_rails=3,
            smoke=False,
            seed_range=[100, 200],
        ),
    )
    with pytest.raises(ValueError, match="overlaps"):
        check_eval(args, pack, VERSION, test, 150)
    check_eval(args, pack, VERSION, test, 10000)


def test_incomplete_pair_not_a_loss_and_iterator_counts():
    def game(winner):
        return (
            dict(
                trajectory=[],
                compute=[{}, {}],
                match_winner=winner,
                first_breaker=0,
                match_finished=winner is not None,
                stop_reason="test",
            ),
            0,
        )

    stats = summarize(iter([[game(0), game(1)], [game(0), game(None)]]))
    assert stats["matches"] == 4 and stats["counts"]["completed"] == 3
    assert stats["win_rate_complete_pairs"] == 0.5 and stats[
        "win_rate_completed"
    ] == pytest.approx(2 / 3)


def test_replay_rejects_evaluation_games():
    with pytest.raises(ValueError, match="Evaluation"):
        list(examples({"evaluation": True, "trajectory": []}))


@pytest.mark.parametrize("bad", [["--workers", "0"], ["--modes", "direct", "direct"]])
def test_parallel_settings_require_unique_outputs(tmp_path, bad):
    with pytest.raises(SystemExit):
        parse_args(["evaluate", "--out", str(tmp_path), "--proposal", "test.pt", *bad])


def test_fixed_dev_counts_before_clearance(board, net):
    from src.game.route_v4.audit import audit

    goals = geometric_aims(board, 3)
    result = audit(
        net, [(board, NineBallContext(), MatchPosition(9, (0, 0), 0), goals)]
    )
    counts = result["metrics"]
    assert counts["macro_top"]["attempted"] == 1
    total = counts["all"]
    assert total["attempted"] == len(goals) == total["executed"] + total["unexecutable"]
    assert total["matched_goal_rate"] <= total["goal_rate"]
    assert total["matched_goal_rate"] <= total["route_match_rate"]
    assert total["foul_rate_executed"] == total["fouls"] / total["executed"]
