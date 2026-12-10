# Phase36: controlled C versus C-prime with identical legality guard

## Why this is needed

Phase35 experiment A (8 pairs, 16 completed race-to-9 matches):
C-prime + geometry + root guard won 10, the otherwise identical unguarded
C-prime won 6. Its aggregate fouls fell from 549/2422 to 287/2576 and
scratches from 210/2422 to 28/2576. This is encouraging but a small
paired match sample; shot-level records are correlated and differ
between policies.

Phase35 experiment B (8 pairs): original C with legacy placement/no
guard won 12, C-prime + geometry + guard won 4. Although C-prime
reduced aggregate fouls (344/2694 vs 466/2567), it did not recover C's
match advantage. B changes **three variables**: State V, cue placement,
and foul guard; it cannot isolate the remaining State-V effect.

Phase36 tests exactly one factor: **C and C-prime State V checkpoints
under the same geometry placement and same Phase35 root-foul guard**.
Both use identical frozen Micro checkpoint, Policy checkpoint, WPA rules,
layout split, search hyperparameters, seed and breaker-balanced pairs.
The existing paired runner uses two games per seed, swapping breaker
identity within each pair.

## Run on DGX without changing prior experiments

```bash
cd ~/research
git fetch origin phase36-state-v-guarded-ablation-v1
git worktree add -b phase36-state-v-guarded-ablation-v1 \
  ~/research_phase36 origin/phase36-state-v-guarded-ablation-v1
ln -s ~/research/artifacts ~/research_phase36/artifacts
cd ~/research_phase36
source ~/miniconda3/etc/profile.d/conda.sh
conda activate bill_sub1
export BILLIARDS_FASTFIZ_BUILD_DIR=/tmp/billiards-fastfiz-wpa-phase22
python -m pytest -q \
  tests/pipelines/evaluation/test_phase35_root_foul_guard.py \
  tests/unit/game/test_nine_ball_mcts_v3.py

manifest=artifacts/runs/phase29_macro_fixed_micro100k_512x4_v1/run_manifest.json
cprime=artifacts/runs/phase31_value_only_64x2_v1/iteration_001/qv/state_v_v3.pt
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=7
set -o pipefail
python -u -m scripts.experiments.eval_phase35_root_foul_guard \
  --training-manifest "$manifest" \
  --cprime-value-checkpoint "$cprime" \
  --comparison value_only_guarded \
  --pairs 8 --start-seed 1750000 \
  --device cuda \
  --output-dir artifacts/runs/phase36_C_vs_Cprime_both_guarded_8pairs_v1 \
  2>&1 | tee phase36_C_vs_Cprime_both_guarded_8pairs_v1.log
```

**Interpretation**: If C still beats C-prime while both have the same
legality guard and cue-placement policy, residual differences must
come from their State V checkpoints (within this controlled comparison),
though not necessarily from a particular training pathology. Inspect
end-to-end match success, rack conversions, search preferences and
State-V calibration before attributing a cause. If C-prime catches up,
the original Phase31 difference interacted substantially with the
configuration of root selection and cue placement.

Do not infer generalization from 8 pairs; choose a separate, fixed,
fresh-seed larger evaluation after development. The evaluation cannot
retroactively determine which part of the original 55-to-9 regression
each intervention repaired because B changes multiple factors.
