"""Join the private historical RGB coordinate cache after exact hash validation.

Legacy NPZ files, including TEST9/10, are opaque bytes: never np.load them.
Only the newly recovered historical256 can enter the array contract validator.
This script does not classify clips, select models, or score translation.
"""
import argparse
import collections
import hashlib
import io
import json
import math
import os
import pathlib
import re
import tempfile
import zipfile

LEGACY_SHA = "5fb836cade95a7e4b1f7b33e7987ec5dd51c686774458dc49b164b368c90e544"
RAW_SHA = "218197acaa188583c1f06d149750af6af0d6b2bd44a627550d55773f5eefb20e"
EXTRACTOR_SHA = "db33a8590f7725ac804d82b168cb085dcddf6cc99295102f207a61116662e004"
LEGACY_ARTIFACTS = {
    15564893184, 15565177788, 15565257420, 15566170754, 15596228899, 15596934418,
    15597074018, 15597784544, 15597882217, 15598810132, 15599364064, 15599647481,
    15599720879, 15599871004, 15599931464, 15600380048, 15600400698, 15600520115,
}
FULL_IDS = {f"{c:03d}_{s:03d}_{r:03d}" for c in range(1, 65) for s in range(1, 11) for r in range(1, 6)}
RECOVERED_IDS = {f"{c:03d}_{s:03d}_001" for c in range(1, 65) for s in (1, 4, 7, 8)}
HEX = re.compile(r"^[0-9a-f]{64}$")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical_json(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)+"\n").encode("utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_zip(z):
    names = z.namelist()
    require(len(names) == len(set(names)), "duplicate ZIP entries")
    require(all(pathlib.PurePosixPath(n).name == n for n in names), "nonlocal ZIP member path")
    require(z.testzip() is None, "ZIP CRC validation failed")
    return set(names)


def identity(ident):
    require(ident in FULL_IDS, "sample ID outside exact64x10x5 grid")
    label, signer, repetition = map(int, ident.split("_"))
    return label, signer, repetition


def validate_row(ident, row, data):
    identity(ident)
    require("error" not in row, "source receipt reports extraction error: " + ident)
    require(HEX.fullmatch(row.get("video_sha256", "")) is not None, "invalid video SHA256")
    require(HEX.fullmatch(row.get("pose_sha256", "")) is not None, "invalid pose SHA256")
    require(digest(data) == row["pose_sha256"], "coordinate bytes differ from source receipt: " + ident)
    require(type(row.get("frames")) is int and 1 <= row["frames"] <= 150, "invalid frame denominator")
    require(type(row.get("hand_frames")) is int and 0 <= row["hand_frames"] <= row["frames"], "invalid hand-frame count")
    require(type(row.get("shoulder_frames")) is int and 0 <= row["shoulder_frames"] <= row["frames"], "invalid shoulder-frame count")
    require(isinstance(row.get("source_fps"), (float, int)) and math.isfinite(row["source_fps"]) and row["source_fps"] > 0, "invalid source FPS")
    return {"video_sha256": row["video_sha256"], "pose_sha256": row["pose_sha256"],
            "frames": row["frames"], "hand_frames": row["hand_frames"],
            "shoulder_frames": row["shoulder_frames"], "source_fps": row["source_fps"],
            "source_width": row.get("source_width"), "source_height": row.get("source_height"),
            "source_frames": row.get("source_frames")}


def read_legacy(path):
    raw = pathlib.Path(path).read_bytes()
    require(digest(raw) == LEGACY_SHA, "legacy backup SHA256 differs from frozen receipt")
    poses, rows, manifests, artifacts = {}, {}, {}, []
    with zipfile.ZipFile(io.BytesIO(raw)) as outer:
        names = validate_zip(outer)
        expected_names = {f"github-actions-artifact-{a}.zip" for a in LEGACY_ARTIFACTS}
        require(names == expected_names, "legacy backup does not contain exactly the18 expected artifacts")
        for name in sorted(names):
            nested_bytes = outer.read(name)
            artifact_id = int(name.removeprefix("github-actions-artifact-").removesuffix(".zip"))
            with zipfile.ZipFile(io.BytesIO(nested_bytes)) as nested:
                files = validate_zip(nested)
                manifest_bytes = nested.read("manifest.json")
                manifest = json.loads(manifest_bytes)
                requested = set(manifest["requested"])
                require(len(manifest["requested"]) == len(requested), "duplicate requested sample ID")
                require(set(manifest["rows"]) == requested, "source manifest row/request mismatch")
                require(manifest["coverage"] == manifest["requested_count"] == len(requested), "incomplete legacy extraction")
                require(manifest["archive_sha256"] == RAW_SHA, "legacy original RGB archive hash differs")
                require(manifest["extractor_sha256"] == EXTRACTOR_SHA, "legacy extractor hash differs")
                require(files == {i+".npz" for i in requested} | {"manifest.json"}, "legacy NPZ set differs from manifest")
                manifest_name = f"manifests/legacy_{artifact_id}.json"
                manifests[manifest_name] = manifest_bytes  # preserve exact source bytes
                for ident in sorted(requested):
                    require(ident not in poses, "duplicate sample across legacy artifacts")
                    _, signer, repetition = identity(ident)
                    require(signer in manifest["signers"] and repetition == manifest["repetition"], "source group identity mismatch")
                    split = "train" if signer <= 6 else "dev" if signer <= 8 else "test"
                    require(manifest["split"] == split, "source split differs from frozen signer split")
                    # Opaque bytes and hash metadata only, for ALL legacy samples.
                    # In particular TEST9/10 must never be parsed as arrays.
                    data = nested.read(ident+".npz")
                    row = validate_row(ident, manifest["rows"][ident], data)
                    row.update(source_manifest=manifest_name, source_artifact=artifact_id, split=split,
                               array_validation="prior_T44_audit; current_run_hash_only")
                    poses[ident] = data
                    rows[ident] = row
                artifacts.append({"artifact_id": artifact_id, "archive_sha256": digest(nested_bytes),
                                  "manifest_sha256": digest(manifest_bytes), "samples": len(requested),
                                  "group": manifest["group"]})
    require(set(poses) == FULL_IDS - RECOVERED_IDS, "legacy sample grid differs from exact2944")
    require(len(poses) == 2944 and len(manifests) == 18, "legacy denominator mismatch")
    return poses, rows, manifests, artifacts


def validate_recovered_array(ident, data, row):
    # Hard guard before importing NumPy or opening ANY array.
    require(ident in RECOVERED_IDS, "array access forbidden outside historical recovery256")
    import numpy as np
    with np.load(io.BytesIO(data), allow_pickle=False) as a:
        require(set(a.files) == {"xy", "mask"}, "unexpected recovered NPZ fields")
        xy, mask = a["xy"], a["mask"]
        require(xy.dtype == np.float32 and mask.dtype == np.bool_, "recovered NPZ dtype differs")
        require(xy.shape == (row["frames"], 75, 2) and mask.shape == (row["frames"], 75), "recovered NPZ dimensions differ")
        require(np.isfinite(xy).all(), "recovered NPZ has nonfinite coordinates")
        require(np.all(xy[~mask] == 0), "recovered NPZ has nonzero coordinates beneath missing mask")
        require(int(mask[:,33:].any(1).sum()) == row["hand_frames"], "recovered hand frames differ")
        require(int(mask[:,11:13].all(1).sum()) == row["shoulder_frames"], "recovered shoulder frames differ")


def read_recovered(path, receipt_path):
    raw = pathlib.Path(path).read_bytes()
    receipt = json.loads(pathlib.Path(receipt_path).read_text(encoding="utf-8"))
    require(receipt["sha256"] == digest(raw) and receipt["bytes"] == len(raw), "decrypted archive differs from authenticated receipt")
    require(receipt["requested"] == receipt["admitted"] == 256 and receipt["test_samples"] == 0, "decryption receipt not complete256")
    require(receipt.get("historical_exposure") is True, "recovery incorrectly describes fresh data")
    poses, rows = {}, {}
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = validate_zip(z)
        require(names == {i+".npz" for i in RECOVERED_IDS} | {"manifest.json", "SHA256SUMS.json"}, "recovered NPZ grid differs from256")
        sums = json.loads(z.read("SHA256SUMS.json"))
        require(set(sums) | {"SHA256SUMS.json"} == names, "recovery hash-manifest file set mismatch")
        for n, expected in sums.items():
            require(digest(z.read(n)) == expected, "recovered inner hash mismatch: " + n)
        manifest_bytes = z.read("manifest.json")
        manifest = json.loads(manifest_bytes)
        require(set(manifest["requested"]) == set(manifest["rows"]) == RECOVERED_IDS, "recovery manifest identity mismatch")
        require(len(manifest["requested"]) == manifest["requested_count"] == manifest["coverage"] == 256, "recovery manifest incomplete")
        require(manifest["archive_sha256"] == RAW_SHA and manifest["extractor_sha256"] == EXTRACTOR_SHA, "recovery source/extractor mismatch")
        require(manifest.get("fatal_error") is None, "recovery reports a fatal error")
        manifest_name = "manifests/recovered_t47.json"
        for ident in sorted(RECOVERED_IDS):
            data = z.read(ident+".npz")
            row = validate_row(ident, manifest["rows"][ident], data)
            validate_recovered_array(ident, data, row)
            _, signer, _ = identity(ident)
            row.update(source_manifest=manifest_name, source_artifact=None,
                       split="train" if signer in (1,4) else "dev",
                       array_validation="current_join_full_contract")
            poses[ident], rows[ident] = data, row
    source = {"private_zip_sha256": digest(raw), "private_zip_bytes": len(raw),
              "ciphertext_sha256": receipt["ciphertext_sha256"],
              "decryption_receipt_sha256": digest(pathlib.Path(receipt_path).read_bytes()),
              "manifest_sha256": digest(manifest_bytes), "github_run_id": manifest.get("github_run_id"),
              "source_commit": manifest.get("source_commit"), "samples": 256}
    return poses, rows, {manifest_name: manifest_bytes}, source


def summarize(rows):
    by_signer = {}
    by_class = {}
    for ident, row in sorted(rows.items()):
        label, signer, _ = identity(ident)
        for mapping, key in ((by_signer, signer), (by_class, label)):
            if key not in mapping:
                mapping[key] = {"clips": 0, "no_hand_clips": 0, "sampled_frames": 0, "hand_frames": 0}
            mapping[key]["clips"] += 1
            mapping[key]["no_hand_clips"] += row["hand_frames"] == 0
            mapping[key]["sampled_frames"] += row["frames"]
            mapping[key]["hand_frames"] += row["hand_frames"]
    return {"samples": len(rows), "no_hand_clips": sum(r["hand_frames"] == 0 for r in rows.values()),
            "by_signer": by_signer, "by_class": by_class,
            "scope": "source-manifest extraction diagnostics, not classification or semantics"}


def write_deterministic_zip(path, files):
    require(not path.exists(), "refusing to overwrite an existing consolidated archive")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".t47-join-", suffix=".zip", dir=path.parent)
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for name in sorted(files):
                info = zipfile.ZipInfo(name, date_time=(1980,1,1,0,0,0))
                info.create_system = 3
                info.external_attr = 0o100600 << 16
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, files[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        with zipfile.ZipFile(tmp) as z:
            require(z.testzip() is None, "consolidated archive CRC failed")
            require(set(z.namelist()) == set(files), "consolidated archive omitted files")
            require(all(digest(z.read(name)) == digest(data) for name, data in files.items()), "consolidated byte-preservation failure")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        if pathlib.Path(tmp).exists():
            pathlib.Path(tmp).unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--legacy", type=pathlib.Path, required=True)
    p.add_argument("--recovered", type=pathlib.Path)
    p.add_argument("--receipt", type=pathlib.Path)
    p.add_argument("--out", type=pathlib.Path)
    p.add_argument("--report", type=pathlib.Path, required=True)
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    if not args.audit_only and any(v is None for v in (args.recovered, args.receipt, args.out)):
        p.error("joining requires --recovered, --receipt and --out")
    protected_paths = {v.resolve() for v in (args.legacy, args.recovered, args.receipt, args.out) if v is not None}
    require(args.report.resolve() not in protected_paths, "report path must differ from all inputs and archive output")
    poses, rows, manifests, artifacts = read_legacy(args.legacy)
    if args.audit_only:
        report = {"mode": "legacy2944_hash_audit_only", "legacy_backup_sha256": LEGACY_SHA,
                  "legacy_artifacts_verified": len(artifacts), "legacy_npz_sha256_verified": len(poses),
                  "array_loads": 0, "test_array_loads": 0, "consolidated_archive_written": False,
                  "missing_coordinates": sorted(FULL_IDS-set(poses)), "diagnostics": summarize(rows),
                  "source_artifacts": artifacts}
    else:
        new_poses, new_rows, new_manifests, new_source = read_recovered(args.recovered, args.receipt)
        require(not set(poses) & set(new_poses), "legacy/recovery IDs overlap")
        poses.update(new_poses); rows.update(new_rows); manifests.update(new_manifests)
        require(set(poses) == set(rows) == FULL_IDS, "joined IDs do not equal complete3200 grid")
        diagnostics = summarize(rows)
        require(all(v["clips"] == 320 for v in diagnostics["by_signer"].values()), "signer denominator differs from320")
        require(all(v["clips"] == 50 for v in diagnostics["by_class"].values()), "class denominator differs from50")
        require(len(manifests) == 19, "expected19 source manifests")
        inventory = {
            "schema": 1, "samples": 3200, "expected_grid": {"classes": 64, "signers": 10, "repetitions": 5},
            "source_original_rgb_sha256": RAW_SHA, "extractor_sha256": EXTRACTOR_SHA,
            "join_script_sha256": digest(pathlib.Path(__file__).read_bytes()),
            "legacy_backup_sha256": LEGACY_SHA, "legacy_artifacts": artifacts,
            "recovered_historical256": new_source, "source_manifests": len(manifests),
            "diagnostics": diagnostics, "rows": {i: rows[i] for i in sorted(rows)},
            "validation_scope": {"legacy2944": "hash and source metadata only; prior T44 array audit",
                                 "recovered256": "hash plus array geometry/mask contracts",
                                 "test_signers9_10": "opaque bytes copied and hashed only; no array access or inference"},
            "classification": False, "translation": False, "model_selection": False,
            "fresh_bank": False, "new_signer_claim": False, "production_modified": False,
            "privacy": "private research cache; no original RGB or corpus text; do not publish",
            "limitations": ["extraction completeness is not semantic improvement",
                            "source ZIP contains historical test coordinates, isolated by metadata for future consumers",
                            "prior256 original extraction used OpenCV4.11; re-extracted with4.13; numeric parity not asserted"],
        }
        files = {f"poses/{i}.npz": poses[i] for i in sorted(poses)}
        files.update(manifests)
        files["inventory.json"] = canonical_json(inventory)
        files["SHA256SUMS.json"] = canonical_json({n: digest(b) for n, b in sorted(files.items())})
        write_deterministic_zip(args.out.resolve(), files)
        output_bytes = args.out.read_bytes()
        report = {"mode": "complete_private_cache", "samples": 3200,
                  "legacy_npz_hashes_verified": 2944, "new_npz_hashes_and_arrays_verified": 256,
                  "source_manifests": 19, "output_entries": len(files), "bytes": len(output_bytes),
                  "sha256": digest(output_bytes), "inventory_sha256": digest(files["inventory.json"]),
                  "exact_original_npz_bytes_preserved": True, "test_array_loads": 0,
                  "classifier_inferences": 0, "translation_metrics": None,
                  "diagnostics": diagnostics, "consolidated_archive_written": True,
                  "output": str(args.out.resolve()), "recovery_source": new_source}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_bytes(canonical_json(report))
    compact = {k: v for k,v in report.items() if k not in ("diagnostics", "source_artifacts", "missing_coordinates")}
    compact["no_hand_clips"] = report["diagnostics"]["no_hand_clips"]
    compact["missing_count"] = len(report.get("missing_coordinates", []))
    print(json.dumps(compact, sort_keys=True))


if __name__ == "__main__":
    main()
