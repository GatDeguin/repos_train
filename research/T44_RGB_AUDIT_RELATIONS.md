# T44 — RGB corpus recovery and development-only relational probe
Date: 2026-12-02 (Argentina). Parent: T43 1b456680b86b50db4ebd79b3b1c784f0c251d689.
## Corpus audit
Runs [expansion](https://github.com/GatDeguin/repos_train/actions/runs/46799015908), [T1](https://github.com/GatDeguin/repos_train/actions/runs/46870076893), [T2](https://github.com/GatDeguin/repos_train/actions/runs/46872560454).
18 ZIPs actually downloaded. All 18 local SHA256 values matched the reported Actions digests; all 2,944 coordinate NPZ SHA256 values matched their manifest; shape, finite coordinates, explicit mask, masked zeros and frame counts validated. Unique IDs, no duplicate video SHA256. One source archive SHA256 218197acaa188583c1f06d149750af6af0d6b2bd44a627550d55773f5eefb20e; frozen extractor SHA256 db33a8590f7725ac804d82b168cb085dcddf6cc99295102f207a61116662e004.
Train 1792/1920; dev 512/640; test 640/640; total 2944/3200. Missing: signers 1,4,7,8 repetition 1 (64 each). No detected hand in 77 clips (train 39, dev 22, test 16); no clip entirely missing shoulder pair. Historical test was inspected only for integrity, not model inference or selection.
## Actual development experiment
Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, CPU. Fixed RidgeClassifier alpha 100, 24 resampled frames. Signers 1–6 training, 7–8 development repetitions 2–5; known historical identities. No tuning on test. The probe is retrospective, not streaming. Baseline is newly trained coordinate/DCT ridge, NOT the stable V6.2 or previous experimental model. Relation features add all within-hand pair distances, selected hand/body and inter-hand distances, pair visibility and frame differences; 5047 vs 1351 features. Mask-only model trained separately (451 features).
| model | top1 | top3 | top5 | macro-F1 | coverage | correct conditional |
|---|---:|---:|---:|---:|---:|---:|
| coordinate |444/512|491/512|496/512|0.859185|490/512|425/490|
| relations |483/512|507/512|510/512|0.940173|490/512|466/490|
| mask only |84/512|179/512|224/512|0.131373|490/512|79/490|
Paired: 47 corrected, 8 regressed, 436 both correct, 21 both wrong. Signer 7: 210→243/256; signer 8: 234→240/256.
Relation model unconditional Top1 negatives: static 190, reversed 179, shuffled 270, blank 8 (zero coverage), no geometry 8 (all /512). Coordinate: 177,128,223,8,8. Mask-only model 84/512. Controls not eliminated; absolute negative scores increased with relations. Coverage policy is no hand ever = abstain, not calibrated. Feature+score runtime on batch CPU roughly 0.81ms/clip versus 0.17ms, not end-to-end.
No promotion: comparison against V6.2 / prior candidate unavailable, additional features/capacity confounded, only two known dev signers, no LSA-T or translation metrics. No main changes, no new Actions dispatched, no corpus data committed.
## Evidence
Private conversation attachments generated:
- T44_evidencia_RGB.zip SHA256 58fa97ac6c0b7c36fb21b3b082a890ebc1f68cad9c28cef4e302943feb13b499 (code, full audit, metrics, fitted probe weights, dev predictions).
- T44_respaldo_privado_extraccion_RGB.zip SHA256 5fb836cade95a7e4b1f7b33e7987ec5dd51c686774458dc49b164b368c90e544 (18 previously authorized original coordinate artifacts; no raw videos; private backup only).
- audit.py SHA256 78d8286d8b5f09b5f69a26cb55f407645d98cd14260ac3c446150b335b2e288b
- dev_probe.py SHA256 906458096224229807bd71eef2e0d5ebde06de1ccda264904ed9324b097b555c
- dev_probe.json SHA256 a9c7d67fd5859baa705c40c8c4420c4c0bf73cec05ff5d28ba8a5678cf279051
Next: recover missing 256 original coordinate files; recover or rerun frozen stable/candidate on identical dev, then matched-capacity temporal ablation and causal LSA-T training. Preserve historical test unopened for new model evaluation until selection is locked; obtain truly unseen recordings for generalization.