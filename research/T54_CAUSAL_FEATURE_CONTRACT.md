# T54 — causal feature contract, 2026-12-03

The inherited T51/T52 feature builder `tools/t51_features.py` uses `elapsed/elapsed[-1]` and `log(duration)`, neither is known at camera-prefix time. Fixed48 indices also depend on future clip length. T54 keeps 873 channels and the same 82 edges, but changes the final clock channels to log1p(elapsed), actual sample dt, and global continuity. This requires retraining; old weights are not compatible. Every native frame supplies visibility and optional identity-break flags, including frames not selected for output. No derivative crosses intervening missing observations, explicit breaks or excessive time gaps. It does not certify hand identity, infer missing geometry, or implement a trained temporal encoder. No data or captions exported.

Run from this branch: `node tools/t54_causal_features.cjs /path/to/t52d_pending_fit_manifest.json` with manifest at [ac2b5bd6](https://github.com/GatDeguin/repos_train/blob/ac2b5bd6bcd74d4e75cb393306bd99bd978fb938/tools/t52d_pending_fit_manifest.json), blob `1f1cb58b1e0061a00d13efe56963d09ec49f16f6`. Executed directly in JavaScript before publication, code commit `5e919ba02460b3fcf875cbc3208acf406b13642b`.

```json
{
  "checks": 1867,
  "feature_dim": 873,
  "edges": 82,
  "clocks": {
    "8": {
      "samples": 113501,
      "max_gap_seconds": 0.13346680013346682,
      "max_gap_native_frames": 4,
      "clips": 612,
      "clips_final_native_not_selected": 463,
      "clips_old_clock_depends_on_total_length": 612
    },
    "16": {
      "samples": 226701,
      "max_gap_seconds": 0.08333333333333333,
      "max_gap_native_frames": 2,
      "clips": 612,
      "clips_final_native_not_selected": 294,
      "clips_old_clock_depends_on_total_length": 612
    },
    "30": {
      "samples": 423585,
      "max_gap_seconds": 0.041666666666666664,
      "max_gap_native_frames": 1,
      "clips": 612,
      "clips_final_native_not_selected": 0,
      "clips_old_clock_depends_on_total_length": 612
    }
  },
  "scope": "synthetic feature contracts and real FIT clock metadata only; no geometry from real clips, learned weights or camera; continuity is observed-mask and caller-break contract, not verified physical hand identity"
}
```

No new semantic improvement, training, test exposure, Actions dispatch, production changes or promotion. The 612 clips supply clock metadata only; synthetic fixtures validate software invariants. At inspection no queued/in-progress Actions runs. The original RGB ZIP and private coordinate backup were not found in current Library search; T47 documents their historic hashes, not newly verified bytes. Default 16 Hz, 75 ms native gap and 150 ms sample gap are engineering assumptions to validate on real camera timestamps. Next attack: port this contract to the training pipeline, compare clock-matched variable-length causal encoder (relation/raw/nuisance) on frozen FIT and separately reserved recording validation, and recover authorized private geometry before training. Do not use historical CAL to select a new final model.
