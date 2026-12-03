# T46A — Fixed-clock selective prefix emission

Executed locally on real RGB LSA64 data recovered in T44, using frozen T45 weights. CAL signer 5 (320); internal diagnostic signer 6 (320), both historical. No historical DEV or TEST used for model selection or inference. Clip start known; no final duration/fraction supplied. Every four frames; first qualifying decision is irrevocable. CAL grid 11 feasible full gates / 27 prefix gates. Both selected persistence 1. Control-aware selection coincided exactly with margin-only selection.

| Evaluation | Full | Prefix |
|---|---:|---:|
| Correct emissions | 208 | 247 |
| Wrong emissions | 10 | 6 |
| Abstentions | 102 | 67 |
| Conditional precision | 95.41% | 97.63% |
| Median observed frames at emission | 24 | 12 |

Paired counts 198 both correct, 49 prefix only, 10 full only, 63 neither. Prefix gate coverage 253/320. No new classifier training. Post-hoc input-integrity repair: require at least one observed frame with two distinct finite visible hand points. No thresholds or weights changed. Zero-geometry emissions 312→0 in both arms, no other decisions changed. Four synthetic contract checks. Prefix emissions on static/reverse/shuffle/mask-preserving shuffle: 82/169/176/213; original-class emissions: 74/107/163/202. Every mask-preserving shuffled clip changed >=50% of geometry frames, median 87.10%. No semantic claim from synthetic corruption. No promotion.

Independent arithmetic and integrity replay: 387 checks. Private conversation evidence ZIP SLT_LSA_T46_emision_y_auditoria.zip SHA256 058fc943c0513e091983477064b97d8fa6ef9abc1c286c61e1b9534784aaddc0; 21 verified payload files, 2697451 bytes. Contains code, weights, logs, trajectories and reports, no coordinates/captions. Source private extraction ZIP SHA256 5fb836cade95a7e4b1f7b33e7987ec5dd51c686774458dc49b164b368c90e544.

T46B residual LSA-T pilot started: https://github.com/GatDeguin/repos_train/actions/runs/47020808227 ; code commit e606aef9eae2596c9caaf1938d52930d1d391cd3. At cutoff in_progress, no metrics. Standard public CPU runner; no new artifact upload. No claim of persisted new checkpoints. T42 archive 13/13 internal hashes verified. Main/V6.2 unchanged. Historical RGB V6.2 ZIP not recovered; extraction remains 2944/3200 from T44. No robust natural LSA translation improvement demonstrated.