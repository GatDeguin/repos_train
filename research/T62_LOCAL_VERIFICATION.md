# T62 — local verification and experiment receipt (2026-12-03)

## Executed locally
Recovered T61 and T56 bundles and verified the Git blob hashes of the reused Python components against their frozen commits. The new readout's local Git blob equals the remote blob c7fbfd10277b8c68033717132efafc450174cc11; SHA-256 a709debfc90a890c01ef14817db851ad88ad618715160165b9a6680265e18fc2.

Python/PyTorch CPU (torch 2.10.0+cpu, NumPy 2.3.5), one thread, fixed seeds. Three models trained for 45 steps, 16 synthetic FIT pairs and 16 separate synthetic holdout pairs. Identical observation multiset, length and masks within each pair; opposite order, common caption features, two exclusive caption features.

| Arm | Strict | Strict with uniform units | FIT loss initial | FIT loss final | Uniform max absolute logits |
|---|---:|---:|---:|---:|---:|
| context | 16/16 | 16/16 | 1.4898629189 | 0.0002990296 | 1.0195173025 |
| units | 16/16 | 0/16 | 1.3159193993 | 0.0007268222 | 0 |
| nuisance | 0/16 | 0/16 | 1.3133010864 | 1.3132617474 | 0 |

Checked finite gradients, unit gradient, padding invariance, no-observation rejection, assignment invariance to common additive score bias and identical nuisance input within paired clips. These are software/optimization fixtures, not new LSA evidence. Test script SHA-256 899ec1e9949f439ffde1924f8dec9f4c9a1b4095966562bd50e43229252ed28e; local JSON Git blob 93da569c3a3323f9506f9bb6256da7c1bd0dea54.

## Actual LSA-T experiment
Run https://github.com/GatDeguin/repos_train/actions/runs/47120810833 , commit e5512feb8c7440593852ed0c38b366dedf9f5353. Verified in_progress at initial receipt. No LSA results claimed yet. Five arms, two seeds, five epochs; recording groups separated within historical TRAIN, with original T30 CAL and T60 CAL/holdout groups excluded by deterministic reconstruction. This is NOT a global blind test. Plan and receipts logged before model selection; official DEV/TEST geometry not acquired. Selection per arm/seed by CAL strict count then loss, earliest epoch. Freeze all checkpoints before acquiring holdout geometry. Report strict four-way preferences, joint assignment, ties, support, coverage, token occurrence, unit entropy, per-recording counts and pair score matrices; no original captions, poses or checkpoint export. Standard public CPU runner, no artifact/cache upload.

## Limitations and decision
A bias-free head and FIT-centered text remove an explicit frequency prior; other priors and shortcut correlations can remain. Soft unit probabilities can encode continuous distinctions; uniformization only proves computational necessity in the unit-only readout, not that discrete linguistic units have been learned. Fixed 4096x48 sketch compresses first-order transitions; collisions remain possible. Histogram arm still uses contextual unit probabilities. Continuity masks establish observed support, not verified physical hand identity. The context and unit arms have identical nominal parameter layout but different active paths/capacity. Reverse/shuffle act within identical mask strata; report actual modified frames and use separate track-shuffle (also destroys inter-landmark synchrony). Weak caption association does not certify semantic facts or free translation. Stable V6.2 unchanged, no promotion, no main edits. RGB ZIP not recovered. Next action: audit finished T62 logs, compare strict and control gaps and hard unit ablation by recording/seed, then decide whether discrete unit learning transfers. Do not tune on the holdout.
