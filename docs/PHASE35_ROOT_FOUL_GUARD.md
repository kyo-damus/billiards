# Phase35: opt-in physically observed root foul guard

## Evidence motivating this isolated intervention

Phase34 same-board C-prime (geometry) replay on three failure-selected
boards retained two scratches:

- 1690522:197: chosen pocket3 DIRECT_ATTACK scratched; Q=-0.9369,
  6 visits, and one-step root-perspective State V=-1.0. Other physically
  legal root actions existed: pocket4 (6 visits), pocket2 (4), SAFETY (3).
- 1690144:40: chosen pocket4 DIRECT_ATTACK scratched; Q≈+0.6041,
  6 visits, one-step root-perspective State V≈+0.589.
  Pocket0 (4 visits), pocket2 (3), SAFETY (3) were physically legal.
- 1690324:190: geometry already switched from scratch to non-foul SAFETY.

The search's default terminal root decision uses (visits, Q, prior);
it does not explicitly use the already-computed foul status of its
first physical shot. The Q/one-step State V measurements may reflect
poor opponent response modeling or value miscalibration, but the
available evidence cannot isolate these mechanisms.

## Implementation and scope

**OFF BY DEFAULT.** `NineBallMCTS(root_foul_guard=True)` caches each
physically executed edge's actual nine-ball rule foul flag/reasons.
After unchanged PUCT simulations and backups, it chooses the
most-visited edge *among confirmed non-foul, executable root edges*.
If none exists, it retains the standard choice. Root edge rollout
visits, priors, Q estimates, backup values and physics are unchanged.
An unvisited or native-invalid edge is **not** regarded as a legal
alternative. No checkpoint is altered.

Important limitation: some intentionally committed fouls may be
strategically justified, and the filter is a policy constraint, not
proof of optimal play. This is separate from cue placement ranking
and should be evaluated before deployment.

## First run: same-board diagnostic (no new training)

```bash
cd ~/research
git fetch origin phase35-root-foul-guard-v1
git worktree add -b phase35-root-foul-guard-v1 \
  ~/research_phase35 origin/phase35-root-foul-guard-v1
ln -s ~/research/artifacts ~/research_phase35/artifacts
cd ~/research_phase35

source ~/miniconda3/etc/profile.d/conda.sh
conda activate bill_sub1
export BILLIARDS_FASTFIZ_BUILD_DIR=/tmp/billiards-fastfiz-wpa-phase22
python -m pytest -q \
  tests/unit/game/test_nine_ball_mcts_v3.py \
  tests/pipelines/evaluation/test_phase34_cprime_placement_mcts.py \
  tests/pipelines/evaluation/test_phase34_cue_placement.py

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=7
set -o pipefail
python -u -m scripts.experiments.diagnose_phase35_root_foul_guard \
  --evaluation-dir artifacts/runs/phase31_C_vs_Cprime_32pairs_v1 \
  --root-diagnostic-dir artifacts/runs/phase31_C_vs_Cprime_mcts_diag_16_v1 \
  --phase34-diagnostic-dir artifacts/runs/phase34_Cprime_original_scratch_mcts_3_v1 \
  --device cuda \
  --output-dir artifacts/runs/phase35_Cprime_geometry_root_guard_3_v1 \
  2>&1 | tee phase35_Cprime_geometry_root_guard_3_v1.log

python -m json.tool \
  artifacts/runs/phase35_Cprime_geometry_root_guard_3_v1/summary.json
```

The script asserts: frozen model SHA-256 through Phase31 config;
Phase34 geometry baseline reproduces chosen goal/visits and physical
outcome exactly; same candidates, priors and root visits with guard
enabled; a non-foul candidate cannot be filtered out when some are
known non-foul. Each original experiment result is read-only; output
is written only into a new guarded directory.

This small, cherry-picked diagnostic may demonstrate that a guard
avoids these particular fouls, but cannot establish robust match strength.
A fresh-seed, paired head-to-head evaluation is needed before judging
whether the guard is beneficial. Only then decide if better physics-aware
evaluation or Micro/State-V retraining is warranted.


## Next: fresh-seed paired match evaluation

The 3-board replay **completed 3/3**. Before guard, C-prime with geometry
scratched twice; with guard, 0/3. The selected Macro goal changed on two
boards; guard was active on all three; there was no fallback.

The matched-board replay is only a targeted mechanism test. Use the
predefined paired-match runner below for the next stage.

**Isolated guard ablation**: both sides are **identical C-prime**
Micro/Policy/State V, both use the **same geometry placement**, both
use the same MCTS settings and rules. The sole difference is the boolean
`root_foul_guard`. A guarded choice may reject a deliberately strategic
foul; use full-match win rate alongside fouls and legal pots.

```bash
cd ~/research_phase35
git pull --ff-only origin phase35-root-foul-guard-v1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate bill_sub1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=7
export BILLIARDS_FASTFIZ_BUILD_DIR=/tmp/billiards-fastfiz-wpa-phase22

python -m pytest -q \
  tests/pipelines/evaluation/test_phase35_root_foul_guard.py \
  tests/unit/game/test_nine_ball_mcts_v3.py

manifest=artifacts/runs/phase29_macro_fixed_micro100k_512x4_v1/run_manifest.json
cprime=artifacts/runs/phase31_value_only_64x2_v1/iteration_001/qv/state_v_v3.pt
set -o pipefail
python -u -m scripts.experiments.eval_phase35_root_foul_guard \
  --training-manifest "$manifest" \
  --cprime-value-checkpoint "$cprime" \
  --comparison guard_only \
  --pairs 1 --start-seed 1730000 \
  --device cuda \
  --output-dir artifacts/runs/phase35_Cprime_guard_only_1pair_v1 \
  2>&1 | tee phase35_Cprime_guard_only_1pair_v1.log
```

The smoke uses one pair (two breaker-balanced matches), so do not
interpret it as significant evidence. For broader development data, use
a separate prespecified seed range (e.g. `--pairs 8 --start-seed
1731000`) and a new output directory, rather than reusing a run
whose `--pairs` is part of its configuration.

**Recovery relative to original Phase31 C**: to address the actual
55–9 regression, the runner also accepts `--comparison recovery_vs_C`.
It pairs **original C + legacy cue placement + no guard** against
**C-prime + geometry placement + guard**. This assesses the
*combined* intervention's win rate; it does not isolate geometry or
guard individually. Use new evaluation seeds (e.g. 1740000) and a
new output directory. Do not claim the original 55–9 comparison has
been reversed from the selected three boards alone.

Both modes save SHA-256-pinned checkpoints, rules, split, seeds,
breaker-balanced pairs, full trajectories, and:
- `physical_shot_outcomes`: total shots, fouls, cue scratches,
  wrong-ball-first, legal target pots, shots after ball in hand;
- `root_guard_active`: number of physical shots where the guard had
  at least one confirmed non-foul root edge;
- `root_guard_changed_decision` and
  `root_guard_prevented_immediate_foul`: reconstructed from saved
  unguarded (visits, Q, prior) decision using the *same* root;
- `root_guard_fallback`: no confirmed legal root edge was available.

Use `--resume` with identical arguments if interrupted, but do not
delete or overwrite previous experiments.
