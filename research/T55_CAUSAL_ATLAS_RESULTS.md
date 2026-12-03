# T55 — trainable causal atlas, 2026-12-03

Parent T54: 1cd865c87c3287460aeb9d2410f5908875075c3f. Research only. No V6.2, main or production changes.

Implementation: tools/t55_causal_atlas.py; reproduction: cd tools && python test_t55.py. Both files were read back via GitHub, and their Git blob hashes matched local executed sources (4174b0bba304631fae48c6e0bad7c5fc85274b65 and f34fe49471b29a73ca152d9ff96a3a7b799b53a8). Seed 551203, one CPU thread. Actual output:

```json
{
  "scope": "synthetic contract only; untrained random weights; no LSA inference, training or camera",
  "seed": 551203,
  "checks_passed": 75,
  "max_abs_difference": 8.58306884765625e-06,
  "parameters": 263969,
  "state_bytes_single_stream_fp32": 12548,
  "cpu_step_ms": {"n": 500, "median": 0.91335, "p95": 1.1593931999999998},
  "rss_peak_kib_process": 277028,
  "python": "3.13.5",
  "torch": "2.10.0+cpu",
  "numpy": "2.3.5",
  "platform": "Linux-6.18.64-x86_64-with-glibc2.41",
  "sha256": {
    "t55_causal_atlas.py": "2a322657bba912448b13e675ed1f5608e778076f3aa3462abb92b21bf7dd5687",
    "test_t55.py": "cc9ba73b73ee68b7b26987c47ebe9a23761fe46e7a4f060362c093de5bfadd59"
  }
}
```

Four causal dilated convolution blocks (d=1,2,4,8, kernel=3, 31 samples receptive field), GRU, 64 soft latent units, context and event head. Prefix state is bounded for inference in no_grad/inference_mode; padding does not advance any state. Test covers variable valid lengths 121/83/1, framewise vs whole prefix vs chunking, future perturbation, padding NaN isolation, all-padding chunk, invalid input rejection, reciprocal four-direction hinge vs additive biases, autograd without optimizer. Tolerance atol=3e-6, rtol=2e-5. Latency only encoder, not camera/extraction/translation; CPU test under one thread. RSS whole process, not state. No learned boundaries or signs. No text encoder or training integration yet. Pooled histogram may discard order; context sequence remains available. Continuous streams need explicit state reset policy; float32 cumulative count eventually loses precision. T54 clocks/masks remain potential nuisance. Reciprocal loss only consumes externally certified pairs and cannot remove nonadditive confounds. Default width=96, units=64 and margin=.1 are engineering defaults, not validated hyperparameters. No new semantic improvement measured.

T47 recovered report again: 3200/3200 extracted historically, RGB ZIP SHA-256 d1f3f63f24da32b8c8a888b5bc7925c372a5ff49c7309fe29ff78b945bab5f04. No matching archive bytes found in library search; direct network DNS unavailable locally. Both repositories returned zero queued and in-progress Actions at inspection. No dispatch, no expenditures, no new test access. Library upload of new local ZIP failed AccessDeny; GitHub branch is durable code/result record. Local ZIP SHA-256 ec0fe8d697b8f934f32f84827d9f2c5d4dc8ead02dde9403f1c4e62f88155d76 (6214 bytes).

Next: acquire authorized FIT geometry with native timestamps, port T54 Python features with JS parity, attach text encoder and certified reciprocal training pairs, freeze untouched recording-group validation, same-clock relation/raw/nuisance with matched capacity/seeds and controls. Do not select on historical CAL or call recording-disjoint signers novel without identity evidence. Confirm frame-level transfer before free translation. No semantic promotion.
