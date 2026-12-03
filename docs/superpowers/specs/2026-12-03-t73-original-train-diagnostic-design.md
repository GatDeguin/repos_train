# T73: original LSA-T poses with explicit historical exposure

## Goal
Continue the authorized SLT-LSA development from the latest verified checkpoint by acquiring the original poses needed for a fixed FIT-only perceptual adaptation. Keep evidence of semantic translation distinct from optimization on exposed training data.

## Findings that determine the design
The T60, T62, T63, T64, T67 and T68 metadata selectors replay exactly. Their union with the original T30 reservations covers all 51 official TRAIN recordings. The earlier 17-recording / 2,268-clip provisional pool is therefore invalid under an all-history exclusion rule. This denial remains an immutable result. It does not establish that official TRAIN cannot be used in a separate development lineage.

## Approaches and decision
1. A global unseen TRAIN reserve has no admissible members; no acquisition or fitting may be triggered from that empty manifest.
2. A separate historically exposed FIT-only diagnostic is the chosen implementation. It follows the previous checkpoint's explicit lineage-specific development alternative. It authenticates source-only LSA64 parents, starts new prediction heads, fixes its budget and never uses its scores for promotion.
3. An independent semantic validation panel remains future work. Existing subtitle stems and synthetic controls do not certify propositions in authentic LSA.

## Fixed contract
- Exact 352 historical T69 FIT IDs in 24 recordings, official TRAIN only. No CAL, DEV or TEST geometry in this experiment.
- Immutable dataset revision 2d50746aac2d6640a5d955e26264424b93401a28 and annotation hash 4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb.
- Parent encoders: archived T68-P cross checkpoints, seeds 681203 and 681204, trained on LSA64 participants 1–4. Their metadata and weights are verified. The newer sparse checkpoint is described in a public report but its private bytes were not recovered, so it is not silently substituted or claimed as the parent.
- New causal future-displacement heads: frozen source encoder, source encoder plus small residual adapter, scratch and nuisance. Six epochs, same schedules, fixed final checkpoint.
- Missing coordinates remain missing. Source units, masks, confidence, clock, body, hands and face remain intact in the private original cache. Training uses 75 body/hand points and no captions.
- Every score is computed on the fitted cohort and labeled in-sample. No generalization, meaning, translation or promotion claim follows.
- Historical reservations remain recorded, including when a current FIT recording had a different role in another lineage. Previous models and manifests are unchanged.

## Delivery
Commit code, tests and non-identifying aggregates to a separate Git branch. Persist private original pose bytes, provenance, source parent weights and new checkpoints with no public corpus upload. Record exact completion and replay status.
