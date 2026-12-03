# T56 — Python causal feature integration, 2026-12-03

Parent T55: 4cc7312b1bf779117f6e2c01d309d6ecb9c16d03. Research only; no production edits, no new Actions run, no expenditures, no evaluation on reserved TEST.

Verified attached T55 ZIP SHA-256 ec0fe8d697b8f934f32f84827d9f2c5d4dc8ead02dde9403f1c4e62f88155d76; matched pinned T55 report. Implemented NumPy port of T54 873-channel causal features and PyTorch right-padding collator. Reference JS arithmetic core transcribed from pinned T54, valid input fixtures only, not full validation parity. 104 planar landmarks, 82 edges; not full H553. Modes relation/raw/nuisance preserve exact clock and mask channels. Test includes 24/29.97/30 FPS, 8/16/30 Hz, missing observations, supplied identity breaks, gap and global break. No inferred hand identity. No optimization, training, camera or real LSA inference.

## Measured locally
Seed 561203, Python 3.13.5, Torch 2.10.0+cpu (one thread), NumPy 2.3.5, Node 22.16.0.
- 214/214 assertions; 27 fixtures, 1,641 retained frames across fixtures.
- 1,432,593/1,432,593 float32 feature values numerically equal to JS reference; max absolute error 0.
- Padded batch vs independent clip and framewise vs whole pooled output: maximum absolute difference 1.564621925354004e-07.
- Gradients finite and present for every parameter; no optimizer.
- Features only: median 0.060036092783505156 ms/native input frame across 10 timed run averages; P95 of those averages 0.06129321752577319 ms. Not a per-frame P95 or complete pipeline latency.

Files tested locally and read back from Github with matching Git blob hashes:
- tools/t56_features.py: fc0d1422f2b76fadf3b47fd7683e60530781dbd7; SHA256 1b964bcb9e4a53fa4538e09ce7ba8f6f8e7a34c8b5e3011fea749f56047716d4
- tools/test_t56.py: de618b0626194b658312fef4e80e86d2693ff0b8; SHA256 177d443014d56c3353f5e321c89030c7b5501e4ba6d15f0dc17b963987db8f3d
- tools/t54_reference.cjs: d164655b57f979d6bade00206565fe8b80393d23; SHA256 b8952b68d351dfcf46f6caee3afc3bb50aa7189a8484cd4719463acb7ed4f355
- unchanged T55 atlas SHA256 2a322657bba912448b13e675ed1f5608e778076f3aa3462abb92b21bf7dd5687.
Reproduce: cd tools && python test_t56.py. Local ZIP SLT_LSA_T56_python_causal_integration.zip SHA256 01748ee91988d533d2ef3eaf55bd6a44c59ef12bcc9f4fbed29ea4c1891981a7 (ZIP integrity verified; not uploaded to private library).

## Data and execution
Both repos returned 0 queued and 0 in-progress Actions. Latest repos_train run was T52D. T47, T52, T52D runs return empty artifact lists. Library search for RGB ZIP and LSA64 DPC ZIP returned unrelated files; no archive bytes recovered. Local DNS for github.com failed; no direct corpus acquisition. Historical T47 report re-read, LSA64 3,200/3,200 documented with private archive hash 27cb2e8033f61816a41f110967808b1418a594516895e60932b0e6bafd7dc3b2 and original RGB ZIP hash d1f3f63f24da32b8c8a888b5bc7925c372a5ff49c7309fe29ff78b945bab5f04; bytes not independently recovered in T56. No evidence of semantic improvement; V6.2 stays stable.

## Next decision
Stop expanding untrained software without real data. Priority is recover authorized native geometry (not receipts) through an isolated, cost-verified run or private archive. Then freeze recording-group validation with verified exposure history, attach text encoder, train equal-clock relation/raw/nuisance comparators and evaluate reciprocal discrimination and free translation under negative controls. T56 preserves T54 defaults; neither sampling frequency nor continuity thresholds calibrated, H553 integration absent, and masked controls may still leak source identity. No novel signers claimed; no metrics for translation or LSA64 newly measured.
