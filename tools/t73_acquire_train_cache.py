#!/usr/bin/env python3
"""Acquire original LSA-T .pose bytes into a private, frozen TRAIN cache.

Admission requires a separately supplied manifest SHA256, the pinned annotation
bytes, and an exact match to the repository's official source catalog. Author
notes never authorize a row. Reserved recordings and non-TRAIN rows are refused;
an empty manifest stops before source/cache access. This is historical diagnostic
material, not a globally blind evaluation set.

Both --cache and --out must be outside Git worktrees. --out receives a shareable
aggregate.json and a PRIVATE private_receipt.json with IDs and source captions.
The cache retains exact source bytes, including confidence, face and source z.
Its first-use pin is transport provenance, not an independent source checksum.
No corpus, downloaded source bytes, or private receipt belongs in the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
from decimal import Decimal, InvalidOperation

import train_data as data
from t41_temporal_downloads import PacedDownloader
from t66_pose_cache import Cache, Spec, atomic


PINNED_REVISION = "2d50746aac2d6640a5d955e26264424b93401a28"
PINNED_ANNOTATIONS_SHA256 = "4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"
PINNED_POSE_BASE = "https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/" + PINNED_REVISION + "/"
CATALOG_PATH = data.CAT / "lsat.json"
MANIFEST_SCHEMA = "t73-train-cache-v1"
SCOPE = "historical_train_fit_only"
MAX_POSE_BYTES = 40 * 1024 * 1024
MAX_METADATA_BYTES = 24 * 1024 * 1024
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
ROW_FIELDS = ("id", "video_ref", "split", "n_frames", "fps", "pose_file")
LAYOUT = {"POSE_LANDMARKS": 33, "FACE_LANDMARKS": 468,
          "LEFT_HAND_LANDMARKS": 21, "RIGHT_HAND_LANDMARKS": 21}


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _read_bytes(path):
    path = pathlib.Path(path)
    if path.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError("metadata exceeds size limit")
    raw = path.read_bytes()
    if not raw or len(raw) > MAX_METADATA_BYTES:
        raise ValueError("empty or oversized metadata")
    return raw


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field: " + key)
        result[key] = value
    return result


def _json(raw):
    return json.loads(raw, object_pairs_hook=_unique_object)


def _frames(value):
    if type(value) is int:
        result = value
    elif isinstance(value, str) and re.fullmatch(r"[0-9]+", value):
        result = int(value)
    else:
        raise ValueError("n_frames must be a positive integer")
    if result <= 0:
        raise ValueError("n_frames must be a positive integer")
    return result


def _fps(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("fps must be positive and finite")
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("fps must be positive and finite") from error
    if not result.is_finite() or result <= 0:
        raise ValueError("fps must be positive and finite")
    return result


def _source_contract():
    source = data.SOURCE["lsat"]
    if (source["revision"] != PINNED_REVISION or source["base"] != PINNED_POSE_BASE
            or source["annotations"] != PINNED_POSE_BASE + "annotations.csv"):
        raise ValueError("official pinned source contract differs from T73")


def _row_equal(left, right, context):
    for field in ROW_FIELDS:
        first, second = left.get(field), right.get(field)
        if field == "n_frames":
            first, second = _frames(first), _frames(second)
        elif field == "fps":
            first, second = _fps(first), _fps(second)
        if first != second:
            raise ValueError(context + " " + field + " differs from pinned source")


def load_manifest(manifest_path, expected_sha256, annotations_path):
    """Return canonical admitted rows only after all metadata checks pass.

The manifest hash is a required external freeze, not inferred from the file.
Top-level provenance/notes may be present but are never admission evidence.
Returned captions come solely from verified annotations and remain private.
This function performs no network request and never reads a pose object.
"""
    if not isinstance(expected_sha256, str) or not HEX64.fullmatch(expected_sha256):
        raise ValueError("manifest SHA256 must be a lowercase 64-character digest")
    raw = _read_bytes(manifest_path)
    if _digest(raw) != expected_sha256:
        raise ValueError("manifest SHA256 differs from the externally frozen digest")
    manifest = _json(raw)
    required = {"schema", "revision", "annotations_sha256", "scope", "reserved_recordings", "rows"}
    if not isinstance(manifest, dict) or not required <= manifest.keys():
        raise ValueError("invalid frozen manifest schema")
    if manifest["schema"] != MANIFEST_SCHEMA or manifest["scope"] != SCOPE:
        raise ValueError("manifest schema/scope must declare historical TRAIN fit only")
    if manifest["revision"] != PINNED_REVISION:
        raise ValueError("manifest revision differs from pinned source")
    if manifest["annotations_sha256"] != PINNED_ANNOTATIONS_SHA256:
        raise ValueError("manifest annotations SHA256 differs from independent pin")
    reserved = manifest["reserved_recordings"]
    if not isinstance(reserved, list) or any(not isinstance(value, str) for value in reserved):
        raise ValueError("reserved_recordings must be a list of recording identifiers")
    for recording in reserved:
        data.safe_id(recording)
    if len(reserved) != len(set(reserved)):
        raise ValueError("duplicate reserved recording")
    reserved_set = set(reserved)
    selected = manifest["rows"]
    if not isinstance(selected, list) or not selected:
        raise ValueError("empty frozen TRAIN manifest; acquisition is blocked")
    seen = set()
    for row in selected:
        if (not isinstance(row, dict) or not set(ROW_FIELDS) <= row.keys()
                or set(row) - set(ROW_FIELDS) - {"pose_url"}):
            raise ValueError("invalid manifest row schema")
        clip_id = data.safe_id(row["id"])
        data.safe_id(row["video_ref"])
        if clip_id in seen:
            raise ValueError("duplicate manifest id")
        seen.add(clip_id)
        if row["split"] != "train":
            raise ValueError("only source TRAIN rows are admitted")
        if row["video_ref"] in reserved_set:
            raise ValueError("manifest selects a reserved recording")
        _frames(row["n_frames"])
        _fps(row["fps"])

    # No source annotation, pose, cache or transport read precedes these gates.
    _source_contract()
    annotation_bytes = _read_bytes(annotations_path)
    if _digest(annotation_bytes) != PINNED_ANNOTATIONS_SHA256:
        raise ValueError("annotations SHA256 differs from independent pin")
    source_rows = data.read_t(annotation_bytes)
    source_by_id = {row["id"]: row for row in source_rows}
    catalog = _json(_read_bytes(CATALOG_PATH))
    if (not isinstance(catalog, dict) or catalog.get("schema") != 1
            or catalog.get("revision") != PINNED_REVISION
            or catalog.get("source_annotation_sha256") != PINNED_ANNOTATIONS_SHA256
            or not isinstance(catalog.get("rows"), list)):
        raise ValueError("catalog metadata does not match the pinned annotations")
    catalog_rows = catalog["rows"]
    if any(not isinstance(row, dict) for row in catalog_rows):
        raise ValueError("invalid catalog row")
    catalog_by_id = {row.get("id"): row for row in catalog_rows}
    if len(catalog_by_id) != len(catalog_rows) or catalog_by_id.keys() != source_by_id.keys():
        raise ValueError("catalog coverage differs from pinned annotations")
    for clip_id, row in catalog_by_id.items():
        _row_equal(row, source_by_id[clip_id], "catalog")
    known_recordings = {row["video_ref"] for row in source_rows}
    if not reserved_set <= known_recordings:
        raise ValueError("reserved recording is absent from pinned source catalog")

    admitted = []
    for row in selected:
        original = source_by_id.get(row["id"])
        if original is None:
            raise ValueError("manifest id is absent from pinned catalog")
        if original["split"] != "train":
            raise ValueError("manifest id does not belong to source TRAIN")
        _row_equal(row, catalog_by_id[row["id"]], "manifest")
        # Check canonical identity as well as the claimed recording above.
        if original["video_ref"] in reserved_set:
            raise ValueError("source TRAIN row belongs to a reserved recording")
        official_url = data.url_t(original["pose_file"], "pose")
        if not official_url.startswith(PINNED_POSE_BASE):
            raise ValueError("pose URL is outside the pinned official source")
        if "pose_url" in row and row["pose_url"] != official_url:
            raise ValueError("pose URL differs from exact official pinned URL")
        canonical = dict(original)
        canonical.update(n_frames=_frames(original["n_frames"]),
                         fps=float(_fps(original["fps"])), pose_url=official_url)
        admitted.append(canonical)
    return dict(schema=MANIFEST_SCHEMA, revision=PINNED_REVISION,
                annotations_sha256=PINNED_ANNOTATIONS_SHA256, scope=SCOPE,
                manifest_sha256=expected_sha256, reserved_recordings=sorted(reserved_set),
                rows=sorted(admitted, key=lambda row: row["id"]))


def decode_pose(raw, row):
    """Decode without changing original bytes; validate source clocks and masks."""
    import numpy as np
    from lsat_pose_bridge import decode

    decoded = decode(raw)
    frames = row["n_frames"]
    if decoded["components"] != LAYOUT:
        raise ValueError("decoded component dimensions differ from source layout")
    # pose-format stores fps as a float32. Require that exact representation,
    # rather than widening a tolerance that could hide a changed source clock.
    if decoded["fps"] != float(np.float32(row["fps"])):
        raise ValueError("decoded fps differs from annotation fps")
    dimensions = np.asarray(decoded["source_dimensions"])
    if dimensions.shape != (2,) or not np.isfinite(dimensions).all() or (dimensions <= 0).any():
        raise ValueError("decoded source dimensions must be positive and finite")
    result = dict(frames=frames, fps=decoded["fps"], source_dimensions=dimensions.tolist())
    for prefix, points, label in (("", 75, "body_hand"), ("face_", 468, "face")):
        xy, mask = decoded[prefix + "xy"], decoded[prefix + "mask"]
        confidence = decoded[prefix + "confidence"]
        z, zmask = decoded[prefix + "z_source"], decoded[prefix + "z_mask"]
        expected_shape = (frames, points)
        if (xy.shape != expected_shape + (2,) or mask.shape != expected_shape
                or confidence.shape != expected_shape or z.shape != expected_shape
                or zmask.shape != expected_shape):
            raise ValueError("decoded frames or landmark dimensions differ from annotations/layout")
        if mask.dtype != np.bool_ or zmask.dtype != np.bool_:
            raise ValueError("decoded masks must be boolean")
        if (not np.isfinite(xy).all() or not np.isfinite(z).all()
                or not np.isfinite(confidence).all() or (confidence < 0).any()
                or (confidence > 1.0001).any()):
            raise ValueError("decoded coordinates/confidence are invalid")
        if ((zmask & ~mask).any() or (confidence[mask] <= 0).any()
                or (xy[~mask] != 0).any() or (z[~zmask] != 0).any()):
            raise ValueError("decoded masks do not agree with confidence/hidden coordinates")
        result[label + "_xy_valid"] = int(mask.sum())
        result[label + "_z_valid"] = int(zmask.sum())
    return decoded, result


def _private_path(value):
    path = pathlib.Path(value).expanduser().resolve()
    if any((parent / ".git").exists() for parent in (path, *path.parents)):
        raise ValueError("cache and private output must remain outside Git worktrees")
    return path


def _write_json(path, value):
    atomic(path, (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                           allow_nan=False) + "\n").encode("utf-8"))


def acquire(manifest_path, expected_sha256, annotations_path, cache_path, out_path,
            *, limit=None, offline=False, downloader=None):
    """Acquire a deterministic prefix (all rows by default) after full admission.

The optional downloader injects transport for synthetic tests; it never bypasses
manifest/catalog checks. Offline mode never constructs or invokes transport.
On interruption, committed per-object receipts support exact-byte resumption.
"""
    manifest = load_manifest(manifest_path, expected_sha256, annotations_path)
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer, or omitted for all rows")
    rows = manifest["rows"] if limit is None else manifest["rows"][:limit]
    cache_root, output = _private_path(cache_path), _private_path(out_path)
    specs = [Spec(dataset="lsat", revision=PINNED_REVISION, clip_id=row["id"],
                  split="train", source_uri=row["pose_url"]) for row in rows]
    cache = Cache(cache_root, specs, max_bytes=MAX_POSE_BYTES)
    output.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not offline and downloader is None:
        downloader = PacedDownloader(requests_per_second=2.)

    def fetch(spec):
        if offline:
            raise FileNotFoundError("offline cache miss or invalid cached object; network is disabled")
        return downloader.get(spec.source_uri, MAX_POSE_BYTES)

    private_rows = []
    statuses = {"downloaded": 0, "hit": 0, "repaired": 0}
    valid_counts = {kind + suffix: 0 for kind in ("body_hand", "face")
                    for suffix in ("_xy_valid", "_z_valid")}
    dimensions_seen = set()
    source_bytes = 0
    decoded_frames = 0
    for row, spec in zip(rows, specs):
        summary = {}

        def validate(raw):
            _, decoded_summary = decode_pose(raw, row)
            summary.update(decoded_summary)

        raw, receipt = cache.obtain(spec, fetch, validate)
        statuses[receipt["status"]] += 1
        source_bytes += len(raw)
        decoded_frames += summary["frames"]
        dimensions_seen.add(tuple(summary["source_dimensions"]))
        for key in valid_counts:
            valid_counts[key] += summary[key]
        private_rows.append({**row, "cache": receipt,
                             "cache_object": "objects/" + receipt["sha256"],
                             "decoded": summary})

    aggregate = dict(
        schema="t73-train-cache-aggregate-v1", scope=SCOPE,
        evidence_class="historical_diagnostic", global_blind_evaluation=False,
        revision=PINNED_REVISION, annotations_sha256=PINNED_ANNOTATIONS_SHA256,
        manifest_sha256=manifest["manifest_sha256"],
        manifest_row_count=len(manifest["rows"]), selected_count=len(rows),
        acquired_count=len(private_rows), reserved_recording_count=len(manifest["reserved_recordings"]),
        offline=bool(offline), cache_status=statuses, original_source_bytes=source_bytes,
        decoded_frames=decoded_frames, body_hand_landmarks=75, face_landmarks=468,
        source_dimensions=[list(value) for value in sorted(dimensions_seen)],
        integrity="first_use_pin", independent_source_checksum=False, **valid_counts,
    )
    private_receipt = dict(
        schema="t73-train-cache-private-receipt-v1", scope=SCOPE,
        evidence_class="historical_diagnostic", global_blind_evaluation=False,
        revision=PINNED_REVISION, annotations_sha256=PINNED_ANNOTATIONS_SHA256,
        manifest_sha256=manifest["manifest_sha256"],
        reserved_recordings=manifest["reserved_recordings"], rows=private_rows,
    )
    _write_json(output / "private_receipt.json", private_receipt)
    _write_json(output / "aggregate.json", aggregate)
    return aggregate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="frozen private TRAIN manifest")
    parser.add_argument("--manifest-sha256", required=True, help="externally frozen manifest SHA256")
    parser.add_argument("--annotations", required=True, help="local pinned original annotations.csv")
    parser.add_argument("--cache", required=True, help="private raw-byte cache outside Git")
    parser.add_argument("--out", required=True, help="private receipt/aggregate directory outside Git")
    parser.add_argument("--limit", type=int, help="deterministic sorted-ID prefix; default: all admitted rows")
    parser.add_argument("--offline", action="store_true", help="refuse every miss without any network access")
    args = parser.parse_args(argv)
    try:
        result = acquire(args.manifest, args.manifest_sha256, args.annotations,
                         args.cache, args.out, limit=args.limit, offline=args.offline)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(2, "T73 acquisition blocked: " + str(error) + "\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
