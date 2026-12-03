# T49R: slope-matched cap 2 versus cap 8

T48 at a5b2073e112cb38b526ceaf0d8cd80e94383c738 found that the T46 cap of 2 makes exact reference-token greedy generation impossible for 938/1023 FIT sequences and 139/144 CAL sequences, even with independently oracle-selected residuals. This is an expressivity obstruction, not a complete causal explanation for one-response collapse and not evidence that raising the cap learns semantics.

## Deliberate model change

Use `delta = cap * tanh(2 * raw / cap)`, with caps 2 and 8. Cap 2 exactly reproduces T46. Both caps start with zero residual and derivative 2 at raw=0. The attainable pairwise correction increases from less than 4 to less than 16 in real arithmetic; floating-point tanh may round to its endpoint. Wider caps still change nonlinear optimization away from zero; this experiment does not isolate representation from every optimization effect.

Use two fixed seeds 461202/461203, four arms per seed: visual/nuisance crossed with cap2/cap8. Reuse the same complete residual initial state within each seed, 1,023 FIT clips, 144 CAL clips, tokenizer, frozen language model, four epochs, batch24, AdamW lr0.001/weight_decay0.004, clip1, and per-sequence-mean CE exactly as T46 visual_ce. No contrast loss is used: the new nuisance CE arms directly match the visual CE arms. CAL token NLL selects each checkpoint, ties choose the earliest epoch. All eight checkpoints and hashes are frozen before DEV pose acquisition.

## Controls and reports

Historical DEV contains 238 clips from seven recordings disjoint from the 43 FIT and six CAL recordings. It is already exposed development data, not a fresh blind evaluation. All visual models receive free greedy generation on original, zero, static, reverse and shuffled inputs. Both visual and nuisance models receive a wrong-clip control restricted to the same recording, similar source length and low lexical caption overlap. Those pairs are not linguistically certified contradictions. Report per-clip hashes/edit receipts, per-recording metrics, WER, CER, chrF++, BLEU, EOS, exact matches, distinct predictions, and changed predictions under interventions. Report correct-minus-wrong source sensitivity as `NLL(wrong source, target) - NLL(correct source, target)` on the same anchor subset. Teacher-forced margins are secondary diagnostics, not generated semantic accuracy.

The zero-geometry trained comparator keeps visibility, duration and source length. The all-padding empty stream is rejected before LM generation; it is distinct from that nuisance comparator. Synthetic preflight checks cap feasibility, identical initial logits and slope, cap2 legacy equality, padding/target-prefix isolation, finite source handling, frozen LM gradients, and the expected first-step output-only gradient followed by a connected visual path. Local scalar production contracts run without PyTorch; the actual network preflight runs in the pinned CPU environment before any source acquisition.

## Evidence and limits

Save residual weights, initial states, selected-checkpoint histories, protocol, acquisition hashes/IDs, output hashes and aggregate/per-recording metric receipts. Source captions, literal predictions, poses and private caches are excluded from the artifact. Report failure evidence if the run aborts. The original frozen LM/tokenizer are required to reload these residual checkpoints.

No TEST acquisition or evaluation. No production or V6.2 changes. Full-clip memory, centered temporal convolution, and source duration remain offline. The test can establish a measured improvement and sensitivity under the declared development controls; it does not establish online latency, new-signer generalization, or linguistic fidelity. No model is automatically promoted from a positive run.
