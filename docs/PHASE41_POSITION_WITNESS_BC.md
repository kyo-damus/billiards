# Phase41: position witness behavior cloning (2026-12-14)

Phase40 development complete. Keep break recovery opt-in; not a default
match-strength improvement. Phase38/39 are provisional execution aids.
Do not feed auxiliary evaluation matches into the old integrated trainers.

First isolate position-control learning. Generate witnessed Position Attack
goals from pre-Phase38 training rollouts using the existing generator and
recover the exact 5D normalized grid action. No explicit Macro shot encoding.
Use the previous Phase26 training and Phase25 development holdout sources,
exclude every exact holdout board from training before random board sampling.
These are development data, not an independent final test. Teacher cases
are conditioned on physically witnessed goals, not an unbiased sample of
all possible shots. Train existing shared actor by latent-mean MSE to atanh
of the exact witness action, with a Direct/Safety anchor to original mean and
log-std. Keep frozen break actor unchanged. No SAC updates, no Macro updates.
Do not carry old critics/entropy state into the inference-only artifact.
Subsequent SAC initialization needs its own explicit contract.

Evaluate original and candidate on the same holdout goals without any
witness fallback or cue clearance; all attempted cases including native
rejections count. Check Position success, exact pot, legal/foul rates,
Direct and Safety regressions; report action error only as secondary.
No checkpoint overwrite. Save teacher tensors, board hashes and summary.

DGX separate worktree phase41-position-witness-bc-v1, existing artifact link,
bill_sub1 and FastFiz build. Run tests/pipelines/micro/test_phase41_position_witness_bc.py
and existing train_nine_ball_micro_sac and position witness tests. Then:
    python -m scripts.experiments.train_phase41_position_witness_bc \
      --micro-checkpoint artifacts/runs/phase28a_micro_frozen_break_lr1e-4_100000_v1/micro_sac_5d.pt \
      --train-rollout-dir artifacts/runs/phase26_race9_fixed_micro_32_v1/iteration_000/rollouts \
      --holdout-rollout-dir artifacts/runs/phase25_race9_fixed_micro_smoke_v1/iteration_000/rollouts \
      --train-boards 512 --holdout-boards 256 --steps 500 \
      --output-dir artifacts/runs/phase41_position_witness_bc_smoke_v1

CPU-only smoke, no new self-play or large training. No DGX results yet.


## DGX smoke result

512/256 unique boards, five exact overlapping boards excluded, 313/137 witnesses. 500 steps: train action MSE .30479 to .03468, holdout .25654 to .10259. Direct success 136/974 to 137/974, Safety 63/256 to 61/256, Position 7/137 to 4/137. Position native cue obstruction rejections 2 to 23. BC actor not adopted; preserve artifacts. No causal claim about why performance declined; related pytest not reported. Next: physics-verified replay seeded SAC from original Phase28a actor, not BC actor.
