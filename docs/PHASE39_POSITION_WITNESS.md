# Phase39: actor-first witnessed Position Attack fallback (2026-12-14)

Phase38 evaluation complete; see RESEARCH_CONTEXT and PHASE38_KICK_RECOVERY_INTEGRATION.
The existing nine-ball outcome-position generator discards the physical shot
that establishes a reachable cue-stop goal. A frozen Micro actor may not
reproduce it. Keep the exact witness separately on the search edge, with the
same Macro goal/encoding/prior. Default OFF; requires outcome_position.
At each expanded search node, try the Micro and its ordinary clearance retry
first. If it fails the existing exact-pot, continuation, stop radius contract
or is physically rejected, replay the witness once. Use it only if that same
contract is verified again. Otherwise preserve the original valid outcome or
propagate its physical rejection. No goal, weight, reward, or checkpoint changes.
This changes effective shot execution, not learned Micro quality. Witness
selection must not be conflated with learned action; no training on these
trajectories until provenance and learning contracts are resolved. Both players
in the comparison have Phase38 recovery enabled; only position fallback differs.
The witness replay is additional compute. Root telemetry records actual
selected source and independently checks achieved stop from live trajectory.
Selected-shot counters do not count all rejected candidate or descendant probes.

DGX: create separate worktree from phase39-position-witness-fallback-v1, link
existing artifacts, activate bill_sub1 and existing FastFiz build. Run pytest:
tests/unit/game/test_nine_ball_position_witness.py
tests/unit/game/test_nine_ball_mcts_v3.py
tests/unit/game/test_nine_ball_kick_recovery.py
tests/pipelines/evaluation/test_phase35_root_foul_guard.py

Use scripts.experiments.eval_phase35_root_foul_guard --comparison position_witness_only
with the existing Phase29 manifest and Cprime path, --pairs 1 --start-seed 1770000,
new output phase39_C_position_witness_1pair_v1. Verify selected witness live
success, zero witness fouls, completion and no missing root reports.
No DGX test/evaluation results yet.


## DGX results (2026-12-14)

1 pair: 2/2 complete, witness side 2 wins. Position success 1/13 vs 15/15, all 15 witnesses verified live. 8 pairs: 16/16 complete, witness side 14 wins vs 2, 6 both-won pairs and 2 split pairs. Position exact pot 67/100 vs 159/159, full success 7/100 vs 159/159. All 150 selected witnesses verified live, zero witness fouls; 9 successes from the ordinary Micro path (possibly clearance-adjusted). Fouls 88/2865 vs 98/2935. All selected kicks verified live (383 and 337). Development evaluation only; selected goal rates do not measure all Micro candidate performance. Related pytest output not reported. Phase39 development evaluation complete.
