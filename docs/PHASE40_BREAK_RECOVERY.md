# Phase40: actor-first WPA break recovery (2026-12-14)

Phase39 development evaluation complete. Keep Phase38 kick recovery and Phase39
position witness enabled on both comparison sides. Prior Phase36 had 152/222
non-foul three-ball-short breaks; current Phase39 summary did not separately
count them. Do not assume that old rate is the current rate.

Phase40 retains the frozen learned break actor and ordinary cue-clearance
retry. If its result is a legal break (with or without pot), keep it. If
foul, three-ball-short or physically rejected, try up to 45 deterministic
shots in the existing WPA decoder (3 speed, 5 aim, 3 vertical-tip values,
3 degrees elevation). Adopt only an actual legal result, preferring a rack
win, then number of object balls pocketed, then proposal order. If none
legal, retain the executable actor result or propagate the original physical
rejection. No reward/goal/weights/rules changes. Extra physical compute, not
equal-compute comparison. This improves effective execution, not the actor.
Default OFF, requires learned_break and WPA rules. Evaluation only; training
contract for all auxiliary shots remains unresolved.

Telemetry counts actual break fouls, non-foul three-ball-short, legal with
pot and legal without pot separately; their sum must equal break shots.
Selected break recovery must equal independently verified live legal breaks.
Counts cover executed trajectory shots, not aborted searches or all probes
from discarded tree branches. No DGX verification yet.

DGX: separate worktree phase40-break-recovery-v1; existing artifacts symlink,
bill_sub1, existing FastFiz build. Related tests:
tests/unit/game/test_nine_ball_break_recovery.py
tests/unit/game/test_nine_ball_position_witness.py
tests/unit/game/test_nine_ball_kick_recovery.py
tests/unit/game/test_nine_ball_mcts_v3.py
tests/pipelines/evaluation/test_phase35_root_foul_guard.py

Use scripts.experiments.eval_phase35_root_foul_guard --comparison break_recovery_only
with Phase29 manifest, Cprime path, --pairs 1 --start-seed 1780000, output
phase40_C_break_recovery_1pair_v1. Both sides identical C checkpoints, geometry,
guard, kick and position fallback; only break recovery differs.


## DGX results (2026-12-14)

1 pair: 1 win each; legal breaks 5/17 vs 17/17; recovery 14/14, all verified live. 8 pairs: 16/16 complete, recovery side 6 wins vs 10 (1 both won, 4 split, 3 both lost). Legal breaks 27/115 vs 114/114; three-ball-short 85 vs 0; break fouls 3 vs 0. Recovery 85/85, all verified live, 3825 probes, no invalid probes. Position and kick witnesses verified live. Overall fouls 59/2387 vs 72/2480. Local legality improved, no demonstrated match-strength gain. Keep opt-in, defer standard adoption and further tuning. Do not infer causal explanation from aggregates. Related pytest not reported. Phase40 development evaluation complete.
