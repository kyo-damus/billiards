# Phase42: physics witness seeded one-shot SAC

Phase41 BC action MSE improved, physical position success declined. Do not
adopt BC actor or use evaluation match data for training. Reuse Phase41
development board split (seed 41001) and exact goal generator. Replay teacher
actions through FastFiz; only physically successful ones enter demo pool.
Float32 replay mismatches are counted and excluded. Collect actor samples
and small local perturbations of position witnesses; simulate every shot,
never label native nonexecution as a foul or valid transition. 25% demo,
25% online/prefill position, 25% direct, 25% safety per SAC batch. No HER.
All transitions terminal. Position reward preserves the legacy exact-pot/
foul terms, replaces narrow stop shaping with 1/(1+d/r) when exact pot and
continuation, plus 2 on full goal success. Other rewards unchanged.
Original Phase28a actor and alpha, new critics and optimizers, 300 critic-only
warmup updates before SAC. Frozen break unchanged. No Macro updates.
This is a combined developmental intervention, not an isolated ablation.
2000 online attempted shots, 256 prefill attempts per tactic, batch64,
lr1e-4, CPU default or explicitly single GPU. Compare actors on identical
holdout cases without witness fallback or clearance. Save complete actor/
critic weights with changed reward contract; legacy SAC resume explicitly
blocked. No automatic adoption. No DGX results yet.


## DGX smoke result / seminar stopping point (2026-12-14)

Run: artifacts/runs/phase42_witness_seeded_sac_smoke_v1/summary.json.
All 313 demonstrations replayed successfully. Prefill: 713/768 accepted.
Online: 557/2000 accepted and updated, 1443 rejected (72.15%). By tactic:
position 343/643, direct 113/658, safety 101/699 accepted. Online mixes
teacher perturbations and actor samples, so not an actor-only success rate.
Paired deterministic holdout without aids: direct 136/974 to 12/974;
position 7/137 to 0/137; safety 63/256 to 23/256. Native cue-interference
rejections 68 to 576, 2 to 100, 21 to 92 respectively (91/1367 to 768/1367).
Do not adopt this candidate. Reward, fresh critics and replay scheme changed
together; the cause of degradation is not established. Excluding invalid
actions is a plausible issue, not a proved explanation. Preserve the run.
Related pytest output not reported. Pause implementation at Phase42 for
seminar preparation; no new training required. Use Phase28a as the Micro
reference; provisional match evaluation configuration retains Phase38/39
execution aids, Phase40 break recovery off. Resume later with isolated
feasibility/training-stability experiments and explicit learning contracts.
