"""Small CPU-first supervised warm-start from exact physics position witnesses.

Use pre-Phase38 training rollouts, NOT paired match evaluation trajectories.
Separate board-disjoint development holdout, evaluate both actors without
witness fallback or cue-clearance correction. No Macro updates or SAC update.
"""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.eval_nine_ball_micro_v3 import record_trial
from scripts.train_nine_ball_micro_sac import TrainingSample, load_training_states, sample_keys
from src.env.multi_ball_fastfiz import MultiBallFastFizSimulator
from src.game.nine_ball_encoding_v3 import (
    MICRO_CONDITIONED_V3_DIM, conditioned_observation_v3, reference_angle_deg,
)
from src.game.nine_ball_learned_agent import MICRO_KIND, NineBallMicroSACAgent, _load_versioned
from src.game.nine_ball_position import (
    _DECODER, _PROBES, generate_outcome_position_goals,
)
from src.game.nine_ball_rules import NineBallRules
from src.game.rack_state import TableGameConfig
from src.pipelines.experiment_io import write_experiment_json


BASE_SHA256 = "c460757309fde1c0eeffa73ba5acde617bf2efc276da621ec4896cc02070505e"


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def board_split(train, holdout, *, train_limit, holdout_limit, seed):
    """Exclude ALL holdout board keys before sampling either split."""
    def unique(samples):
        result = {}
        for sample in samples:
            result.setdefault(sample_keys(sample)[0], sample)
        return result
    train, holdout = unique(train), unique(holdout)
    overlap = set(train).intersection(holdout)
    for key in overlap:
        del train[key]
    rng = np.random.default_rng(seed)
    def choose(pool, limit):
        keys = sorted(pool)
        indices = rng.choice(len(keys), min(limit, len(keys)), replace=False)
        return [pool[keys[int(i)]] for i in sorted(indices)]
    return choose(train, train_limit), choose(holdout, holdout_limit), len(overlap)


def witness_action(state, goal, shot):
    """Recover the exact normalized grid action, not an approximate inverse."""
    heading = reference_angle_deg(state, goal)
    matches = [a for a in _PROBES if _DECODER.decode(a, heading) == shot]
    if len(matches) != 1:
        raise ValueError("Position witness does not identify a unique decoder proposal")
    return np.asarray(matches[0], dtype=np.float32)


def generate_cases(boards, simulator, rules):
    cases, teachers = defaultdict(list), []
    for board in boards:
        witnesses = {}
        goals = generate_outcome_position_goals(
            board.state, board.context, simulator, rules,
            learned_safety=True, witnesses=witnesses,
        )
        for goal in goals:
            if goal.explicit_shot is not None:
                continue
            sample = TrainingSample(board.state, board.context, goal)
            cases[goal.kind].append(sample)
            if goal.kind == "POSITION_ATTACK":
                teachers.append((sample, witness_action(board.state, goal, witnesses[goal])))
    return cases, teachers


def observations(samples):
    return torch.from_numpy(np.stack([
        conditioned_observation_v3(s.state, s.selected_goal, s.context) for s in samples
    ]).astype(np.float32))


def bc_step(actor, optimizer, x, y, anchor, anchor_mean, anchor_std, weight):
    mean, _ = actor(x)
    am, ast = actor(anchor)
    imitation = F.mse_loss(mean, torch.atanh(y))
    preserve = F.mse_loss(am, anchor_mean) + F.mse_loss(ast, anchor_std)
    loss = imitation + weight * preserve
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(imitation.detach()), float(preserve.detach())


def compare(base, candidate, cases, simulator, rules):
    result = {}
    for kind, samples in sorted(cases.items()):
        metrics = {}
        paired = Counter(both=0, base_only=0, candidate_only=0, neither=0)
        counts = {name: Counter(attempted=0, executed=0, physics_rejected=0,
                               fouls=0, legal=0, exact_target_pot=0, goal_success=0)
                  for name in ("base", "candidate")}
        rejections = {name: Counter() for name in counts}
        for sample in samples:
            a, b = (record_trial(
                agent, sample, simulator, rules, counts[name], rejections[name],
                outcome_position=True, cue_clearance_retry=False,
            ) for name, agent in (("base", base), ("candidate", candidate)))
            paired[{(True, True): "both", (True, False): "base_only",
                    (False, True): "candidate_only", (False, False): "neither"}[a, b]] += 1
        for name, c in counts.items():
            metrics[name] = {**c, "goal_success_rate": c["goal_success"] / len(samples),
                             "legal_rate": c["legal"] / len(samples),
                             "physics_rejection_reasons": dict(rejections[name])}
        result[kind] = {"cases": len(samples), **metrics, "paired_goal_success": dict(paired)}
    return result


def run(args):
    if min(args.train_boards, args.holdout_boards, args.steps, args.batch_size) < 1:
        raise ValueError("Positive board limits, steps and batch size required")
    if args.lr <= 0 or args.anchor_weight < 0 or args.seed < 0:
        raise ValueError("Invalid learning parameters")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    if args.train_rollout_dir.resolve() == args.holdout_rollout_dir.resolve():
        raise ValueError("Distinct training and holdout rollout directories required")
    if file_hash(args.micro_checkpoint) != BASE_SHA256:
        raise ValueError("Expected fixed Phase28a Micro checkpoint SHA-256")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    options = dict(goal_source="uniform", wpa_break_rules=True)
    train, holdout, overlap = board_split(
        load_training_states(args.train_rollout_dir, **options),
        load_training_states(args.holdout_rollout_dir, **options),
        train_limit=args.train_boards, holdout_limit=args.holdout_boards, seed=args.seed,
    )
    simulator = MultiBallFastFizSimulator(TableGameConfig.nine_ball_inventory())
    simulator.require_head_string_crossings()
    rules = NineBallRules(wpa_break_rules=True)
    train_cases, teacher = generate_cases(train, simulator, rules)
    holdout_cases, holdout_teacher = generate_cases(holdout, simulator, rules)
    if min(len(teacher), len(holdout_teacher)) < 8:
        raise ValueError(f"Need at least 8 witnessed goals per split: {len(teacher)}, {len(holdout_teacher)}")
    anchors = train_cases["DIRECT_ATTACK"] + train_cases["SAFETY"]
    if not anchors:
        raise ValueError("No non-position anchor cases")
    checkpoint = _load_versioned(args.micro_checkpoint, model_kind=MICRO_KIND,
                                 state_dim=MICRO_CONDITIONED_V3_DIM, action_dim=5)
    if "frozen_break" not in checkpoint:
        raise ValueError("Expected frozen break actor")
    base = NineBallMicroSACAgent(args.micro_checkpoint, device="cpu")
    candidate = deepcopy(base)
    actor = candidate.actor
    actor.train()
    x = observations([s for s, _ in teacher])
    y = torch.from_numpy(np.stack([a for _, a in teacher]))
    ax = observations(anchors)
    with torch.no_grad():
        am, ast = base.actor(ax)
        initial_mse = F.mse_loss(base.actor.deterministic(x), y).item()
    opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    history = []
    for step in range(args.steps):
        i = rng.integers(len(x), size=min(args.batch_size, len(x)))
        j = rng.integers(len(ax), size=min(args.batch_size, len(ax)))
        bc, anchor = bc_step(actor, opt, x[i], y[i], ax[j], am[j], ast[j], args.anchor_weight)
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == args.steps:
            history.append({"step": step + 1, "imitation_loss": bc, "anchor_loss": anchor})
            print(f"step={step+1} imitation_loss={bc:.6f} anchor_loss={anchor:.6f}", flush=True)
    actor.eval()
    hx = observations([s for s, _ in holdout_teacher])
    hy = torch.from_numpy(np.stack([a for _, a in holdout_teacher]))
    with torch.no_grad():
        mse = F.mse_loss(actor.deterministic(x), y).item()
        holdout_mse = {"base": F.mse_loss(base.actor.deterministic(hx), hy).item(),
                       "candidate": F.mse_loss(actor.deterministic(hx), hy).item()}
        drift = F.mse_loss(actor.deterministic(ax), base.actor.deterministic(ax)).sqrt().item()
    evaluation = compare(base, candidate, holdout_cases, simulator, rules)
    summary = {
        "kind": "phase41_position_witness_bc_development",
        "base_checkpoint": str(args.micro_checkpoint), "base_sha256": BASE_SHA256,
        "train_rollout_dir": str(args.train_rollout_dir),
        "holdout_rollout_dir": str(args.holdout_rollout_dir),
        "train_boards": len(train), "holdout_boards": len(holdout),
        "excluded_train_holdout_board_overlaps": overlap,
        "train_witnesses": len(teacher), "holdout_witnesses": len(holdout_teacher),
        "train_cases": {k: len(v) for k, v in train_cases.items()},
        "holdout_cases": {k: len(v) for k, v in holdout_cases.items()},
        "anchor_cases": len(anchors), "seed": args.seed,
        "steps": args.steps, "batch_size": args.batch_size, "lr": args.lr,
        "anchor_weight": args.anchor_weight, "history": history,
        "train_action_mse_before": initial_mse, "train_action_mse_after": mse,
        "holdout_witness_action_mse": holdout_mse, "anchor_action_rmse": drift,
        "evaluation": evaluation,
        "evaluation_execution": "deterministic actor only; no position witness or cue clearance",
        "checkpoint_contract": "inference-only actor warm-start; no critics/entropy/optimizer; frozen break unchanged",
    }
    # Do not silently pair a modified actor with stale SAC critics or optimizer.
    output = {k: deepcopy(checkpoint[k]) for k in
              ("format_version", "model_kind", "state_dim", "action_dim", "hidden_dim", "frozen_break")}
    output["actor"] = actor.state_dict()
    output["phase41_bc_inference_only"] = True
    output["source_checkpoint_sha256"] = BASE_SHA256
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.save(output, args.output_dir / "micro_position_bc_actor.pt")
    np.savez_compressed(args.output_dir / "witness_data.npz",
                        train_observation=x.numpy(), train_action=y.numpy(),
                        holdout_observation=hx.numpy(), holdout_action=hy.numpy(),
                        anchor_observation=ax.numpy(),
                        train_board_hashes=np.asarray([hashlib.sha256(sample_keys(s)[0]).hexdigest() for s in train]),
                        holdout_board_hashes=np.asarray([hashlib.sha256(sample_keys(s)[0]).hexdigest() for s in holdout]))
    write_experiment_json(args.output_dir / "summary.json", summary)
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--micro-checkpoint", type=Path, required=True)
    p.add_argument("--train-rollout-dir", type=Path, required=True)
    p.add_argument("--holdout-rollout-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--train-boards", type=int, default=512)
    p.add_argument("--holdout-boards", type=int, default=256)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--anchor-weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=41001)
    return p.parse_args(argv)


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), ensure_ascii=False, indent=2))
