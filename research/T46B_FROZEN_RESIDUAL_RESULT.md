# T46B closed: frozen-language residual did not improve reliable LSA-T translation

## Verified execution
Run https://github.com/GatDeguin/repos_train/actions/runs/47020808227 ; job 143961720825 completed successfully on 2026-12-03 at 02:40:55 UTC (2026-12-02 23:40:55 Buenos Aires). Producer commit e606aef9eae2596c9caaf1938d52930d1d391cd3. This note closes the previously pending T46B entry; it does not promote a model.

The actual runner trained 3 residual arms for 4 epochs on 1,023 FIT clips, selected checkpoints on 144 CAL clips, then acquired 238 historical DEV clips. Recording counts: 43/6/7, disjoint. CAL selected epochs: visual CE 3, visual contrast 1, nuisance contrast 1. 1,010/1,023 FIT anchors had matched-recording negatives. These are low lexical-overlap pairs, not certified opposite meanings. DEV was reused; TEST remained closed.

## Measured generation on 238 historical DEV clips
WER/CER are fractions; chrF++ and BLEU4 use their 0–100 scale. Greedy generation received no reference tokens.

| Model | WER | CER | chrF++ | BLEU4 | Distinct outputs | Exact |
|---|---:|---:|---:|---:|---:|---:|
| T42 visual reloaded | 0.993658671078026 | 0.9339399285084258 | 1.9872430118408735 | 0 | 2 | 0/238 |
| T42 language reloaded | 0.9988971601874828 | 0.9236340002785386 | 2.207707422976036 | 0 | 1 | 0/238 |
| T46 visual CE | 0.996415770609319 | 0.9178311127617103 | 2.5401850235381853 | 0.01660492203172612 | 6 | 0/238 |
| T46 visual contrast | 0.9988971601874828 | 0.9236340002785386 | 2.207707422976036 | 0 | 1 | 0/238 |
| T46 nuisance contrast | 0.9988971601874828 | 0.9236340002785386 | 2.207707422976036 | 0 | 1 | 0/238 |

Visual CE improves chrF++ by 0.552942 and lowers CER by 1.610882 percentage points relative to T42 visual, while WER worsens by 0.275710 percentage points. Six distinct predictions across 238 clips still show severe generation collapse. This is not robust semantic improvement.

Visual contrast's original, zero-geometry, static, shuffled and reversed views have exactly equal reported generation aggregates to the frozen language model. Literal outputs and prediction hashes were not exported, so equality of aggregates does not prove byte-identical hypotheses across views. Controls were not run for visual CE, the lowest-CAL-loss arm. Its small metric differences cannot be reliably attributed to geometry.

## Paired compatibility is not translation
Of 119 historical pairs, assigned / strict correct: T42 visual 62/0; visual CE 70/2; visual contrast 72/0; nuisance contrast 67/1. The frozen language comparator has 119 ties and 0 assigned/strict. These use reference-conditioned NLL and must not be reported as freely generated translations or Top-1 lexical accuracy.

## Audits, hashes and limitations
Independent audit executed 34 checks of source blob hashes, syntax, selection arithmetic, chronology, denominators and aggregate consistency, all passed. It is not reinference and cannot recompute text metrics without per-clip evidence. Exact recovered job-log SHA256: d946748f92ebb938fe463a969a14257a9a81126f9e22489a1f1da7efa48ffaf1.

Frozen residual hashes recorded by runner (bytes NOT persisted):
- visual CE: ccb5124cb93b76163aa3e481b206ef4756a05fe16590cf4a7767f169de7954a2
- visual contrast: c40c3c0a37050fb6050cc1c1dc4aee066b0b4789becf3263b17a5780de93c721
- nuisance contrast: df2628557973de195e3b25a7d96092cc51f9ef4c2dcbe5c2dcd547392d5435cc

Frozen parent language SHA256: 680f517f57c48cb70fdfa7a6e224da371051ee1b5dbb1ab072bf0b9a182ace4a. GloSL source revision 2d50746aac2d6640a5d955e26264424b93401a28; annotation SHA256 4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb. The workflow used public standard Ubuntu CPU and no new artifact upload. New weights were ephemeral; a hash is not a recoverable checkpoint.

The centered source convolution and total-duration feature are retrospective; this is not causal camera translation. Blank-stream abstention was declared but not executed. No factual fidelity, negation/number/referent/omission/hallucination audit, BERTScore, per-recording semantic intervals or end-to-end camera latency was produced. No new signer claim. No direct V6.2 translator comparison was possible within this run. No changes to main, V6.2 or production dependencies.

## Decision and next hypothesis
No promotion, no claim of robust semantic improvement. Stop treating better teacher-forced association as evidence of translation. Before another decoder sweep, establish learnability/alignment and source dependence on a small predeclared FIT diagnostic, with a matched CE nuisance control and free-generation controls for the selected arm. In parallel, recover the exact V6.2 RGB package and historical missing extraction groups, keeping historical exposure explicit. T43-C-N run 47021826248 was already active at recovery; it was inspected without duplication or modification.
