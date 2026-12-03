# T42 — causal incremental adapter — 2026-12-02

## Scope and lineage
Base commit 88c5b3632e52af2d287e9cb6819578bb5dfc656e (T41). T41 matched temporal resolution run 46996035305 and third-seed run 47000420051 were in progress on inspection. Neither was duplicated. T39 and T40 completed; their artifacts exist (15662095891 and 15663340603); contents not evaluated here. No production or main changes, no new training job, no source data or weights published. No access to LSA64_V6_2_experimento_RGB_128.zip by exact-title library search.

## Implemented
T41 symmetric convolutions, GroupNorm across time, retrospective sample indices and total-duration feature cannot directly run causally. T42 uses left-only convolutions, per-timestep channel GroupNorm, exact incremental sum/max/logsumexp/stable softmax pooling, plus timestamped causal descriptors and 16 Hz target clock. The new duration feature is elapsed time, not final clip duration. No final-frame injection. Missing landmarks remain masked. The 104 normalized xy points match T41 shape; this is not H553 extraction. Single stream, explicit reset, no learned boundary detector. Full-prefix pooling is not continuous segmentation.

## Measured locally (CPU, torch 2.10.0, synthetic only)
- Seed 421202, random shape-compatible model, 256 frames, 101 output logits.
- 9 prefix comparisons against independent vectorized causal reference.
- Max evidence difference 2.0563602447509766e-06; local difference 1.1324882507324219e-06; future suffix perturbation difference 1.0728836059570312e-06. Tolerance 1e-5. Reset pass.
- State tensors 1549 float32 values / 6196 bytes (excluding weights, runtime overhead, features and history of acquisition).
- Median per-step 0.5681570000035663 ms, p95 0.6231389999982184 ms. Model only; not camera or end-to-end.
- Feature test seed 421203, 400 irregular native frames, 253 emitted, 99 identical prefix frames despite future perturbation. Independent physical-velocity max error 7.62939453125e-06; peak history 10 frames; nonmonotonic timestamp rejected.

## Reproduction
From research/t42: python test_stream.py --fixture; python test_features.py. With PYTHONPATH=../../tools, python test_stream.py uses actual Atlas architecture but random weights. The locally tested four Python files were uploaded and Git blob IDs compared to git hash-object locally:
t42_stream.py 8044a1653fed62657e9fe76b449cb8f5fccea9c8
t42_features.py ba532813a53e4294d32aa68059a2a4f9ab5b7a26
test_stream.py f8e1684bfb1347603a10a618fb23ca35c5967eab
test_features.py 0202dfe96670114c781c9d9e84f1079621633f38
ZIP SHA256 3a106424b9db60abe9fde2caf3ae8676d6ce5496eb0f66fcc02d6ca7b364faec. Library upload denied; GitHub branch preserves code and evidence. No measured semantic improvement, no new comparison with V6.2, no trained checkpoint loaded.

## Next attack
After T41 results, select architecture on CAL only. Train a causal batch implementation (current reference is inference-only) with exactly the stream feature contract and the same training cohort; pair with offline and trained nuisance arms. Evaluate prefix meaning, final accuracy, abstention, error types and boundary latency on newly reserved recordings. Do not promote by synthetic parity or historical DEV. Need causal upstream normalization, actual extraction and camera-domain measurement; no end-to-end real-time certification. Maintain V6.2 rollback.
