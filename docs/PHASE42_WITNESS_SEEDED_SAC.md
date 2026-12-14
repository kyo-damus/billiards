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
