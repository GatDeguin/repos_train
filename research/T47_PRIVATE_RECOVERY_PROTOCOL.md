# T47 — Historical RGB coordinate recovery

This is a recovery operation, not a new learning experiment. Re-extract exactly the256 historical LSA64 clips from repetition1, signers1/4 (historicalFIT128) and7/8 (historicalDEV128). These recordings were already used before T1/T2. No new signer or new blind bank is claimed. TEST signers9/10 are not selected, decoded or evaluated.

Use the unchanged V6.2 Tasks extractor and unchanged `extract_camera_panel.task`. Frozen source, original ZIP, each original video, and both MediaPipe model binaries are hash verified. Read the official1.9GB archive once to runner disk; decompress only selected members for extraction. Runtime is Python3.13, NumPy2.3.5, MediaPipe0.10.32, OpenCV-contrib4.13.0.92, gdown5.2.0, cryptography50.0.0. Two worker processes; timeout25minutes. Batch resource/timing measurements are not physical-camera latency.

Validate every produced NPZ as finite float32 T×75×2 XY and boolean T×75 mask, zero coordinates where absent, 1–150frames, and matching frame/hand/shoulder receipts. The denominator remains256 on partial failure. No-hand extraction remains an admitted extraction with explicit zero-hand status; it is not a successful recognition. Original256 previously used OpenCV4.11.0.86, so no byte-equivalence to unavailable old NPZ is asserted.

## Private transfer and cost boundary

No new Actions artifact or cache is uploaded. The standard ubuntu24.04 runner is used in the existing public research repository. No larger runner, paid API or production dependency change is requested.

The coordinate ZIP and complete receipts remain private in the ephemeral runner. Before transfer, encrypt the ZIP with a random AES256 key, GCM nonce12bytes, fixed associated data `T47`, and RSA3072 OAEP-SHA256 key wrapping. Only the recipient public key is in the repository; its SHA256 is `a7b46f6b1fca5adbac86f45674b8db5732e862aa325b6f3573c8c9c1bb538f81`. The private key is stored separately by the authorized coordinator and never sent to the runner or included in Git/logs.

The log contains aggregate extraction counts/resources, metadata/hash receipts, and the authenticated ciphertext encoded in4096character chunks. Bound the framed encrypted payload below8MB. Require complete contiguous unique chunks and matching completion marker, ciphertext hash, AEAD authentication, plaintext hash, ZIP CRC and all inner file hashes before admitting a local recovery. Local decryption uses `tools/t47_decrypt_local.py`; no coordinates are published unencrypted. Missing/truncated log chunks produce an explicit failure, not partial silent data admission.

The original corpus is not mirrored in Git. The recovered private archive may be persisted only in the owner's authorized private workspace. Preserve the stable V6.2 ZIP and weights unchanged. No classifier prediction, calibration, semantic metric, or promotion occurs in this extraction run.
