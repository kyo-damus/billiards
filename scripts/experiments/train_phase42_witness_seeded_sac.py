"""One-shot SAC with physics-verified position demonstrations and shaped rewards.

Separate development experiment, no Macro updates, no Phase38+ match data.
Start from the original actor, fresh critics for the changed reward, frozen
break unchanged. Evaluate deterministic actor on the Phase41 holdout with
all execution aids OFF.
"""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from scripts.experiments.train_phase41_position_witness_bc import (
    BASE_SHA256, board_split, compare, file_hash, generate_cases,
)
from scripts.train_nine_ball_micro_sac import (
    execute_valid_training_shot, load_training_states, micro_reward,
    resolve_device,
)
from src.env.multi_ball_fastfiz import MultiBallFastFizSimulator
from src.game.nine_ball_encoding_v3 import (
    MICRO_CONDITIONED_V3_DIM, conditioned_observation_v3, reference_angle_deg,
)
from src.game.nine_ball_learned_agent import MICRO_KIND, NineBallMicroSACAgent, _load_versioned
from src.game.nine_ball_physics_guard import InvalidPhysicalTransition
from src.game.nine_ball_position import position_goal_metrics
from src.game.nine_ball_rules import NineBallRules
from src.game.rack_state import TableGameConfig
from src.micro.replay_buffer import ReplayBuffer
from src.micro.sac import SACAgent
from src.micro.shot_control import Shot5DDecoder
from src.pipelines.experiment_io import write_experiment_json

KINDS = ("POSITION_ATTACK", "DIRECT_ATTACK", "SAFETY")
DECODER = Shot5DDecoder()


def reward_for(sample, physical, outcome):
    goal = sample.selected_goal
    if goal.kind != "POSITION_ATTACK":
        return micro_reward(goal, sample.state, physical, outcome, outcome_position=True)
    # Preserve base legal-pot/foul terms. Replace the old narrow stop bonus
    # with a graded continuation-distance term and an explicit full-goal bonus.
    plain = replace(goal, cue_stop_xy=None, cue_stop_radius=None)
    reward, _ = micro_reward(plain, sample.state, physical, outcome, outcome_position=True)
    m = position_goal_metrics(sample.state, goal, physical, outcome)
    if m["continuation"]:
        reward += 1.0 / (1.0 + m["stop_distance_m"] / goal.cue_stop_radius)
        reward += 2.0 * int(m["success"])
    return reward, m["success"]


def collect_one(sample, action, simulator, rules, replay, counts, *, require_success=False):
    """Replay contains only accepted native physical transitions, all terminal."""
    goal, state, context = sample.selected_goal, sample.state, sample.context
    obs = conditioned_observation_v3(state, goal, context)
    action = np.asarray(action, dtype=np.float32)
    shot = DECODER.decode(action, reference_angle_deg(state, goal))
    counts["attempted"] += 1
    try:
        physical, outcome = execute_valid_training_shot(simulator, rules, state, goal, context, shot)
    except InvalidPhysicalTransition:
        counts["physics_rejected"] += 1
        if require_success:
            counts["teacher_replay_failed"] += 1
        return False
    reward, success = reward_for(sample, physical, outcome)
    if require_success and not success:
        counts["teacher_replay_failed"] += 1
        return False
    replay.push(obs, action, reward, np.zeros_like(obs), True)
    counts["accepted"] += 1
    counts["success"] += int(success)
    counts["fouls"] += int(outcome.foul)
    counts["reward_sum"] += float(reward)
    return True


def mixed_batch(demo, replay, batch_size, device):
    """Fixed 25% verified teacher, 25% position, 25% direct, 25% safety."""
    if batch_size < 4 or batch_size % 4:
        raise ValueError("Batch size must be a positive multiple of four")
    sources = [demo, *(replay[k] for k in KINDS)]
    # Replacement is unnecessary; every pool must have at least one quarter.
    parts = [pool.sample(batch_size // 4, device) for pool in sources]
    return tuple(torch.cat(tensors, dim=0) for tensors in zip(*parts))


def critic_warmup(agent, batch):
    states, actions, rewards, _, dones = batch
    if not torch.all(dones == 1):
        raise ValueError("Expected one-shot terminal transitions")
    q1, q2 = agent.critic(states, actions)
    loss = F.mse_loss(q1, rewards) + F.mse_loss(q2, rewards)
    agent.critic_optimizer.zero_grad()
    loss.backward()
    agent.critic_optimizer.step()
    agent._soft_update_target()
    return float(loss.detach())


def run(args):
    if min(args.train_boards, args.holdout_boards, args.steps, args.prefill_per_goal,
           args.critic_warmup, args.batch_size) < 1 or args.batch_size % 4:
        raise ValueError("Invalid positive budgets or batch size")
    if args.lr <= 0 or args.seed < 0 or not 0 <= args.teacher_explore <= 1:
        raise ValueError("Invalid learning settings")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output_dir}")
    if args.train_rollout_dir.resolve() == args.holdout_rollout_dir.resolve():
        raise ValueError("Use separate development split directories")
    if file_hash(args.micro_checkpoint) != BASE_SHA256:
        raise ValueError("Expected original Phase28a checkpoint, not Phase41 BC actor")
    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = resolve_device(args.device)
    # Same board selection as Phase41, distinct online sampling RNG.
    options = dict(goal_source="uniform", wpa_break_rules=True)
    train, holdout, overlap = board_split(
        load_training_states(args.train_rollout_dir, **options),
        load_training_states(args.holdout_rollout_dir, **options),
        train_limit=args.train_boards, holdout_limit=args.holdout_boards, seed=args.split_seed,
    )
    simulator = MultiBallFastFizSimulator(TableGameConfig.nine_ball_inventory())
    simulator.require_head_string_crossings()
    rules = NineBallRules(wpa_break_rules=True)
    train_cases, teacher = generate_cases(train, simulator, rules)
    holdout_cases, holdout_teacher = generate_cases(holdout, simulator, rules)
    if min(len(teacher), len(holdout_teacher)) < args.batch_size // 4:
        raise ValueError("Too few witnessed position goals")
    if any(not train_cases[k] for k in KINDS):
        raise ValueError("Missing a training goal type")
    ckpt = _load_versioned(args.micro_checkpoint, model_kind=MICRO_KIND,
                           state_dim=MICRO_CONDITIONED_V3_DIM, action_dim=5)
    if "frozen_break" not in ckpt:
        raise ValueError("Expected original frozen break actor")
    base = NineBallMicroSACAgent(args.micro_checkpoint, device="cpu")
    agent = SACAgent(state_dim=MICRO_CONDITIONED_V3_DIM, action_dim=5,
                     hidden_dim=int(ckpt["hidden_dim"]), learning_rate=args.lr,
                     device=device)
    agent.actor.load_state_dict(ckpt["actor"], strict=True)
    # Actor is inherited, but the old critic's reward contract is not.
    with torch.no_grad():
        agent.log_alpha.copy_(torch.as_tensor(ckpt["log_alpha"], device=device))
    demo = ReplayBuffer(capacity=len(teacher))
    demo_counts = Counter()
    verified_teacher = []
    for sample, action in teacher:
        # Float32 normalized actions are replayed and verified again. Never
        # label a non-reproducible witness as success.
        if collect_one(sample, action, simulator, rules, demo, demo_counts, require_success=True):
            verified_teacher.append((sample, action))
    teacher = verified_teacher
    if len(demo) < args.batch_size // 4:
        raise ValueError("Too few physically replayed teacher actions")
    replay = {k: ReplayBuffer(capacity=max(10000, args.steps + args.prefill_per_goal))
              for k in KINDS}
    prefill = {k: Counter() for k in KINDS}
    online = {k: Counter() for k in KINDS}
    def sample_action(kind):
        if kind == "POSITION_ATTACK" and rng.random() < args.teacher_explore:
            sample, action = teacher[int(rng.integers(len(teacher)))]
            # Small local search around a verified teacher, NOT a fabricated
            # label. Perturb all five controls and simulate the actual action.
            noise = rng.normal(0, [0.12, 0.025, 0.06, 0.03, 0.08])
            return sample, np.clip(action + noise, -1, 1).astype(np.float32)
        sample = train_cases[kind][int(rng.integers(len(train_cases[kind])))]
        obs = conditioned_observation_v3(sample.state, sample.selected_goal, sample.context)
        return sample, agent.select_action(obs, deterministic=False)
    for kind in KINDS:
        for _ in range(args.prefill_per_goal):
            sample, action = sample_action(kind)
            collect_one(sample, action, simulator, rules, replay[kind], prefill[kind])
        if len(replay[kind]) < args.batch_size // 4:
            raise ValueError(f"Insufficient valid prefill for {kind}")
    for i in range(args.critic_warmup):
        qloss = critic_warmup(agent, mixed_batch(demo, replay, args.batch_size, device))
    print(f"teacher={len(demo)} prefill={ {k: len(v) for k,v in replay.items()} } critic_warmup_loss={qloss:.6f}", flush=True)
    logs = []
    updates = 0
    for step in range(1, args.steps + 1):
        kind = KINDS[int(rng.integers(len(KINDS)))]
        sample, action = sample_action(kind)
        if collect_one(sample, action, simulator, rules, replay[kind], online[kind]):
            losses = agent.update(mixed_batch(demo, replay, args.batch_size, device))
            updates += 1
        if step % 250 == 0 or step == args.steps:
            log = {"attempt": step, "updates": updates,
                   "online": {k: dict(v) for k, v in online.items()},
                   "losses": losses if updates else None}
            logs.append(log)
            print(json.dumps(log), flush=True)
    if not updates:
        raise ValueError("No valid online training transitions")
    candidate = deepcopy(base)
    candidate.actor.load_state_dict(agent.actor.state_dict())
    candidate.actor.eval()
    evaluation = compare(base, candidate, holdout_cases, simulator, rules)
    summary = {
        "kind": "phase42_witness_seeded_sac_development",
        "base_checkpoint": str(args.micro_checkpoint), "base_sha256": BASE_SHA256,
        "train_rollout_dir": str(args.train_rollout_dir), "holdout_rollout_dir": str(args.holdout_rollout_dir),
        "train_boards": len(train), "holdout_boards": len(holdout),
        "excluded_train_holdout_board_overlaps": overlap,
        "train_witnesses": len(teacher), "holdout_witnesses": len(holdout_teacher),
        "split_seed": args.split_seed, "seed": args.seed, "device": device,
        "steps_attempted": args.steps, "sac_updates": updates, "critic_warmup_updates": args.critic_warmup,
        "batch_size": args.batch_size, "lr": args.lr, "teacher_explore": args.teacher_explore,
        "demo": dict(demo_counts), "prefill": {k: dict(v) for k,v in prefill.items()},
        "online": {k: dict(v) for k,v in online.items()}, "logs": logs,
        "reward_contract": "phase42_position_continuation_distance_plus_full_goal_bonus_v1",
        "evaluation": evaluation,
        "evaluation_execution": "deterministic actor only; no position witness or cue clearance",
    }
    # All critic weights reflect this new reward, not the legacy trainer's
    # reward. Save full state for explicit future continuation, NOT a drop-in
    # legacy SAC checkpoint. Standard inference loader can load the actor.
    output = {k: deepcopy(ckpt[k]) for k in
              ("format_version", "model_kind", "state_dim", "action_dim", "hidden_dim", "frozen_break")}
    output.update(actor={k:v.detach().cpu() for k,v in agent.actor.state_dict().items()},
                  critic={k:v.detach().cpu() for k,v in agent.critic.state_dict().items()},
                  critic_target={k:v.detach().cpu() for k,v in agent.critic_target.state_dict().items()},
                  log_alpha=agent.log_alpha.detach().cpu(),
                  reward_contract=summary["reward_contract"], phase42_sac_updates=updates,
                  source_checkpoint_sha256=BASE_SHA256, legacy_sac_resume_forbidden=True)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.save(output, args.output_dir / "micro_phase42_sac.pt")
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
    p.add_argument("--split-seed", type=int, default=41001)
    p.add_argument("--seed", type=int, default=42001)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--prefill-per-goal", type=int, default=256)
    p.add_argument("--critic-warmup", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--teacher-explore", type=float, default=0.5)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    return p.parse_args(argv)


if __name__ == "__main__":
    print(json.dumps(run(parse_args()), ensure_ascii=False, indent=2))
