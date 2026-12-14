# Phase38: root-only kick recovery integration

Phase37b found a verified legal kick on 24/32 failure-selected boards,
including 16/24 previously unresolved boards. The straight center
path was obstructed on 31/32; all 473 previous invalid probes had
native cue-stick-collision precondition 128, placement 0. Extra
clearance probes did not recover any previously unresolved board.

Implementation is opt-in and off by default. For non-break physical
root decisions, after normal MCTS, if the Phase35 guard has no
confirmed legal executable edge, test up to 48 reflected kick proposals
with the same FastFiz and rules. Keep up to four legal, event-verified
kicks, ranked by rack win, target pot, turn retention, proposal order.
Run a fresh MCTS over these explicit shots, with uniform root priors
rather than untrained Macro Policy scores. Reverify actual kick events
and legality on each new root edge. If no candidate or the rescue
search fails, retain the original tree. No original Q is reused.
An original search that fails before completion is not rescued.
The additional search uses its own normal simulation budget; this is
a bounded additional compute intervention, not equal-compute ablation.

Existing goal encoding uses SAFETY with an explicit physical shot for
emergency legal contact. This is not proof of tactical safety. A
separate recovery report identifies the selected action and prior
source. Learned Micro and State V are unchanged. Opponent/descendant
nodes still use the ordinary search candidates. Root-only recovery
therefore does not provide a fully consistent model of future
recovery-capable opponents. Do not train on recovery trajectories yet:
the Macro teacher and Micro behavior/recovery provenance contract
must be deliberately extended before resuming integrated learning.

## DGX smoke: C vs same C plus recovery

```bash
cd ~/research
git fetch origin phase38-kick-recovery-integration-v1
git worktree add -b phase38-kick-recovery-integration-v1 \
  ~/research_phase38 origin/phase38-kick-recovery-integration-v1
ln -s ~/research/artifacts ~/research_phase38/artifacts
cd ~/research_phase38
conda activate bill_sub1
export BILLIARDS_FASTFIZ_BUILD_DIR=/tmp/billiards-fastfiz-wpa-phase22

python -m pytest -q \
  tests/unit/game/test_nine_ball_kick_recovery.py \
  tests/unit/game/test_nine_ball_mcts_v3.py \
  tests/pipelines/evaluation/test_phase35_root_foul_guard.py

manifest=artifacts/runs/phase29_macro_fixed_micro100k_512x4_v1/run_manifest.json
cprime=artifacts/runs/phase31_value_only_64x2_v1/iteration_001/qv/state_v_v3.pt
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=7
set -o pipefail
python -u -m scripts.experiments.eval_phase35_root_foul_guard \
  --training-manifest "$manifest" \
  --cprime-value-checkpoint "$cprime" \
  --comparison kick_recovery_only \
  --pairs 1 --start-seed 1760000 \
  --device cuda \
  --output-dir artifacts/runs/phase38_C_kick_recovery_1pair_v1 \
  2>&1 | tee phase38_C_kick_recovery_1pair_v1.log
```

Both sides use original C weights, geometry placement, and the root
foul guard. The C-prime input is required by the shared runner but
not used for either player in this mode. A one-pair smoke is solely
for operation/telemetry checks; larger fresh-seed tests are needed for
win-rate claims. Compare attempted vs selected, selected vs live verified,
selected fouls, failed re-searches, and total foul rates; preserve all
prior outputs. Guard selection-change counters measure only the chosen
root's own visits/Q/prior, so recovery interventions have separate counts.


## DGX reported results (2026-12-14)

1 pair, seed 1760000: 2/2 completed, recovery 2 wins, fouls 36/292 vs 9/340; selected 31 of 40 attempts, all 31 verified live, no selected fouls or re-search errors.
8 pairs, seed 1761000: 16/16 completed, recovery 13 wins vs 3; paired wins 6/8, split 1/8, lost both 1/8. Fouls 349/2542 vs 56/2657, legal target pots 512 vs 614. Selected 231 of 287 attempts, all 231 verified live, zero selected fouls and re-search errors. 13728 probes and 5544 extra simulations. Development evaluation only, not equal compute or final independent validation. Related pytest output not reported. Phase38 development evaluation complete; keep original checkpoints and runs.
