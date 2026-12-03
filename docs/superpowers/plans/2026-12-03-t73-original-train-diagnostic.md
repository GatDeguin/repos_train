# T73 Original TRAIN Diagnostic Implementation Plan

> **For agentic workers:** Follow the frozen design and implement each task with independent review. Do not change the cohort after inspecting outcomes.

**Goal:** Execute an original-pose, source-authenticated, FIT-only perceptual adaptation and preserve it reproducibly.

**Architecture:** Keep conservative global denial separate from a lineage-specific development manifest. Reuse the T66 content-addressed cache and original GloSL decoder. A causal source encoder and new prediction heads learn only from the specified FIT data.

**Tech Stack:** Python, NumPy, PyTorch 2.10 CPU, pose-format 0.15, safetensors.

**Spec:** docs/superpowers/specs/2026-12-03-t73-original-train-diagnostic-design.md

## Global Constraints
Official TRAIN only; exact 352 IDs / 24 recordings; original pose bytes remain private; no evaluation-based checkpoint selection; six fixed epochs; all performance is in-sample diagnostic; no production promotion.

## Review Focus
- Metadata altered to relabel DEV/TEST as TRAIN must fail before acquisition.
- Original source hashes, decoded clocks and missing-value masks must survive offline replay.
- Loading another head or a target-exposed encoder must fail parent verification.
- Future target values must not enter causal input or normalization.
- Private identifiers and coordinates must not enter the public commit.

## Tasks
- [x] Replay historical roles and verify six plan hashes; freeze the empty conservative manifest.
- [x] Implement the strict cache interface and rejection tests for metadata, reservations, source URLs and empty admission.
- [x] Implement and freeze the separate lineage-specific diagnostic manifest with parent and cohort authentication.
- [x] Acquire original FIT poses and replay the entire cache without network: 352 clips, 118,998 native frames, 352 offline hits, zero requests.
- [x] Implement and test causal adaptation, execute the fixed budget, reload all saved checkpoints and recalculate diagnostics: 8 models, 4,579 FIT windows, six fixed epochs, exact reload parity.
- [x] Independently review outputs and prepare code/aggregates for publication: all 114 engineering tests pass; the public report contains no private clip/recording IDs.
- [x] Persist the verified private evidence archive and all four original-pose shards: five successful writes with confirmed file identities and local metadata; 735,842,520 compressed bytes total. See `research/T73D_CHECKPOINT_20261203.json`.

## Completed scientific result

The adapter's mean coordinate-weighted FIT MAE is 0.094000979 versus 0.094633733 for the frozen source encoder (0.6686% reduction). Scratch reaches 0.089802934 and has more trainable parameters. These results establish neither a transfer advantage over scratch nor generalization or semantic improvement. An additional post-freeze, untuned constant-velocity reference loses to persistence on the same targets. See `research/T73D_RESULTADOS_20261203.md` and `research/T73D_FIT_RESULTS_20261203.json`.
