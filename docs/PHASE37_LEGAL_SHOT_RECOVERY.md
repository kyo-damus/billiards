# Phase37: bounded legal-shot recovery diagnostic

Phase36 completed 16/16 matches. Both C and C-prime used geometry
placement and the root legality guard. C won 9, C-prime 7. This is
a small paired development sample, not conclusive model superiority.

Guard consistency: 4686 physical shots with a confirmed non-foul
candidate, zero fouls; all 619 fallback shots fouled. Of those 619,
583 were selected DIRECT_ATTACK, 31 SAFETY and 5 BREAK.
These are counts of *selected* goals, not independent tests of every
strategy. The zero selected POSITION_ATTACK fouls are not evidence
that the Micro actor can reliably reach the cue-stop target.
There were also 152 illegal breaks among 222 break shots, a separate
WPA three-ball requirement issue (not included in the 619 fouls).
This should be addressed separately.

## Scope

Determine if a bounded search in the physical shot space can recover
legal shots on known fallback boards before committing to expensive
Micro retraining. We do not modify MCTS, policy teacher targets, reward,
or any model weights. Proposals are an offline, same-board test.

- Sample 16 non-break fallback foul boards from each side, at most
  one per match first, then fill from remaining distinct boards.
  Sample selection uses a fixed seed and does not use recovery outcomes.
- Replay the exact recorded physical shot and verify rule outcome.
- Test up to 24 local perturbations of the actually executed Micro shot
  (including any previous native cue-clearance adjustment).
- Test up to 24 geometric lowest-ball-contact and pocket-aim probes.
- Count board coverage of any legal shot, any legal target pot and
  any legal turn retention/rack win. Native non-execution is separately
  counted, never a rule foul or a legal shot.
- Do not interpret center-aim contact probes as proven tactical SAFETY,
  or legal-target-pot coverage as a learned success probability.
  These are bounded candidate pools, not an exhaustive search; the
  geometry and local pools may overlap and vary in size after deduplication.

## DGX smoke

No GPU or checkpoint loading is required; only FastFiz and the logged
physical shot are used. Source Phase36 results are read-only.

```bash
cd ~/research
git fetch origin phase37-legal-shot-recovery-v1
git worktree add -b phase37-legal-shot-recovery-v1 \
  ~/research_phase37 origin/phase37-legal-shot-recovery-v1
ln -s ~/research/artifacts ~/research_phase37/artifacts
cd ~/research_phase37
conda activate bill_sub1
export BILLIARDS_FASTFIZ_BUILD_DIR=/tmp/billiards-fastfiz-wpa-phase22

python -m pytest -q \
  tests/pipelines/evaluation/test_phase37_legal_shot_recovery.py

set -o pipefail
python -u -m scripts.experiments.diagnose_phase37_legal_shot_recovery \
  --evaluation-dir artifacts/runs/phase36_C_vs_Cprime_both_guarded_8pairs_v1 \
  --per-side 16 --budget 24 --seed 37001 \
  --output-dir artifacts/runs/phase37_legal_shot_recovery_32boards_v1 \
  2>&1 | tee phase37_legal_shot_recovery_32boards_v1.log
```

The maximum number of shot replays is 32 * (1 + 2 * 24) = 1568.
There is no MCTS tree exploration or learning loop in this run.

If bounded proposals yield high legal coverage, integrate an opt-in
Micro recovery only in the guard fallback case, keeping the selected
Macro goal and executed physical control provenance explicit. Before
training, ensure Macro visit targets and any overridden action agree
with the chosen behavior; do not attach the old MCTS Q estimate to a
different physical shot. If coverage is poor, investigate obstruction,
kick/bank shot candidates and Micro training on hard states. Even a high
legal recovery rate will need independent match evaluation and may not
improve strategic shot quality.


## Phase37b: kick routes and native cue clearance

Phase37 recovered only 8/32 boards (local 4/32, geometry 8/32,
union 8/32), with 24 unresolved. There were 193/768 local and
280/768 geometry invalid transitions. These results do not support
integrating both original proposal pools into live MCTS yet.

Phase37b reuses the exact 32 recorded source boards, verifies baseline
reproduction, tallies the saved invalid-transition error strings,
and compares up to 48 one-cushion reflected aim proposals and up to
24 elevated cue-clearance retries on previously rejected cue-stick
collision proposals. A legal verified kick requires native cue-ball
rail contact before first cue-object contact. Direct-center obstruction
is only a geometric proxy. The reflected paths approximate cushion
dynamics; they are not guaranteed feasible.

```bash
cd ~/research_phase37
git pull --ff-only origin phase37-legal-shot-recovery-v1
python -m pytest -q tests/pipelines/evaluation/test_phase37b_kick_clearance.py
set -o pipefail
python -u -m scripts.experiments.diagnose_phase37b_kick_clearance \
  --phase37-dir artifacts/runs/phase37_legal_shot_recovery_32boards_v1 \
  --kick-budget 48 --clearance-budget 24 \
  --output-dir artifacts/runs/phase37b_kick_clearance_32boards_v1 \
  2>&1 | tee phase37b_kick_clearance_32boards_v1.log
```

No GPU, checkpoint loading, training, or live MCTS changes. At most
32*(1+48+24) physical attempts. The results are development-selected
board coverage, not independent test-set performance.
