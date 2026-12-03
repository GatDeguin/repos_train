"""Replay the historical global reservation union without reading any poses.

Public output contains only aggregate counts, source locators, and digests.
Clip identities and recording roles are written only to --private-out, which
must resolve outside this repository. This global-union audit does not assess
a separately declared lineage-specific, historically exposed FIT diagnostic.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import random

REPO = Path(__file__).resolve().parents[1]
REVISION = "2d50746aac2d6640a5d955e26264424b93401a28"
ANNOTATION_SHA256 = "4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"
SELECTOR_SHA256 = "71a3efaecce01360a704c05af84b9a703dd045f007d019686a2f2b17946d8689"
SELECTOR_COMMIT = "d309f892c5048d082eeea8ffb9d92b0f746dd884"
PLAN_SHA256 = {
    "T60": "c88c023f5fe740281bba0d071108fee0fb73f634741a4662bb93306212a38be7",
    "T62": "a244bfa4ff09ac0dd543fb6129cbf50a7f32642b0dfbc22cd2cdd5dcb43b1886",
    "T63": "c643f393c7680c2a2a4859b17db0a53bf772aedfd5f0aadd860f3fb7a3463a64",
    "T64": "c3f07eb1461281250e1e6b8269a4c46ab68815b3394cbbe715f485c83733c8e1",
    "T67": "f63e45f1948708d2f66df64ef48cef87daf1c7842ebc6112ea33fcc22111f065",
    "T68": "d8d49aadb09f7b2dd774e69769115adca0582681d2145fe8cc8aed945acb5f0c",
}
EXECUTION_SOURCES = {
    "T60": {
        "commit": "a52a6711a57ea7a682dd52575449d0be5420b35b",
        "run": 47111648250,
        "job": 144271672917,
        "script": "tools/t60_causal_alignment.py",
        "script_sha256": "94c0922e1ab8aaf2c3e06a4faa5672a124a1fa90490bd554a58fe6711a9834b3",
        "acquired_clips": {"fit": 640, "cal": 72, "holdout": 72},
    },
    "T62": {
        "commit": "e5512feb8c7440593852ed0c38b366dedf9f5353",
        "run": 47120810833,
        "job": 144304006056,
        "script": "tools/t62_train_evidence.py",
        "script_sha256": "c523ede2cb1d36ebda6dcce3e1caff5b88b5873d8336324733a587f747902783",
        "acquired_clips": {"fit": 480, "cal": 72, "holdout": 72},
    },
    "T69": {
        "commit": SELECTOR_COMMIT,
        "run": 47147202976,
        "job": 144398397911,
        "script": "tools/t69_contrast_census.py",
        "script_sha256": SELECTOR_SHA256,
    },
    "T72": {
        "commit": "0807ea920cd031befbdd76ae2cdcee4d6fb70f29",
        "run": 47152615113,
        "job": 144417900380,
        "script": "tools/t72_partial_rank.py",
        "script_sha256": "fe40a9182242d3eb07f46184a8264a1816de80da4052cab23876f12f5f78a13f",
    },
}


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def require(condition: bool, message: str) -> None:
    # Privacy and lineage gates must still run under python -O.
    if not condition:
        raise ValueError(message)


def private_directory(value: Path) -> Path:
    resolved = value.expanduser().resolve()
    require(not resolved.is_relative_to(REPO), "--private-out must resolve outside the repository")
    require(not resolved.exists() or resolved.is_dir(), "--private-out must be a directory")
    return resolved


def load_selector():
    source = Path(__file__).with_name("t69_contrast_census.py")
    require(sha256(source.read_bytes()) == SELECTOR_SHA256, "historical selector digest mismatch")
    spec = importlib.util.spec_from_file_location("t73_pinned_t69", source)
    require(spec is not None and spec.loader is not None, "historical selector cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reconstruct(annotations: Path):
    raw = annotations.read_bytes()
    require(sha256(raw) == ANNOTATION_SHA256, "annotation digest mismatch")
    selector = load_selector()
    rows = selector.eligible(raw)
    require(len(rows) == 6046, "historical eligible row count mismatch")
    counts = collections.Counter(row["video_ref"] for row in rows)
    keys = sorted(key for key, count in counts.items() if count >= 30)
    random.Random(301202).shuffle(keys)
    retired = set()
    for key in keys:
        retired.add(key)
        if len(retired) >= 6 and sum(counts[group] for group in retired) >= 440:
            break
    g60 = sorted(set(counts) - retired, key=lambda key: selector.h("T60" + key))
    g62 = sorted(set(g60[12:]), key=lambda key: selector.h("T62" + key))
    pool = set(g62[12:])
    groups = {
        "T30": {"cal": retired},
        "T60": {"holdout": set(g60[:6]), "cal": set(g60[6:12]), "fit": set(g60[12:])},
        "T62": {"holdout": set(g62[:6]), "cal": set(g62[6:12]), "fit": set(g62[12:])},
    }
    plans = {}
    for name, count, limit, seed in (("T63", 5, 144, 631200), ("T64", 4, 180, 641200)):
        ordered = sorted(pool, key=lambda key: selector.h(name + key))
        groups[name] = {
            "holdout": set(ordered[:count]),
            "cal": set(ordered[count:2 * count]),
            "fit": set(ordered[2 * count:]),
        }
        plans[name] = selector.select(
            rows, groups[name], (("holdout", 6 * count), ("cal", 6 * count), ("fit", limit)), seed
        )
    candidates = sorted(
        (key for key in pool if selector.h(key)[:16] in selector.SIGNED_CAND),
        key=lambda key: selector.h("T67" + key),
    )
    require(len(candidates) == 8, "T67 candidate recording count mismatch")
    groups["T67"] = {
        "holdout": set(candidates[:4]), "cal": set(candidates[4:]), "fit": pool - set(candidates)
    }
    plans["T67"] = selector.select(
        rows, groups["T67"], (("holdout", 24), ("cal", 24), ("fit", 180)), 671200
    )
    prior_ids = {
        row["id"] for plan in plans.values() for pairs in plan.values()
        for pair in pairs for row in pair["members"]
    }
    groups["T68"] = {
        stage: {pair["episode"] for pair in pairs} for stage, pairs in plans["T67"].items()
    }
    plans["T68"] = selector.select(
        rows, groups["T68"], (("holdout", 30), ("cal", 30), ("fit", 240)), 681200, prior_ids
    )
    plans["T60"] = selector.select(
        rows, groups["T60"], (("holdout", 36), ("cal", 36), ("fit", 320)), 601200
    )
    plans["T62"] = selector.select(
        rows, groups["T62"], (("holdout", 36), ("cal", 36), ("fit", 240)), 621200
    )
    digests = {name: selector.digest(plans[name]) for name in PLAN_SHA256}
    require(digests == PLAN_SHA256, "historical plan digest mismatch")
    official = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    train = [row for row in official if row["split"] == "train"]
    train_groups = {row["video_ref"] for row in train}
    require(len(train) == 6747 and len(train_groups) == 51, "official TRAIN catalog mismatch")
    roles = collections.defaultdict(dict)
    reasons = collections.defaultdict(set)
    steps = []
    reserved = set()
    for name in ("T30", "T60", "T62", "T63", "T64", "T67", "T68"):
        partitions = groups[name]
        current = set(partitions.get("cal", set())) | set(partitions.get("holdout", set()))
        new = current - reserved
        reserved |= current
        steps.append({
            "stage": name, "declared_reserve": len(current), "newly_excluded": len(new),
            "cumulative_reserved": len(reserved), "remaining_train_recordings": len(train_groups - reserved),
        })
        for stage, recording_set in partitions.items():
            for recording in recording_set:
                roles[recording][name] = stage
                if stage in ("cal", "holdout"):
                    reasons[recording].add(name + ":" + stage)
    require(reserved == train_groups, "verified reservation subset no longer covers all TRAIN")
    unknown = train_groups - set(roles)
    require(not unknown, "unassigned TRAIN recording")
    # Planned groups are reservations even if no candidate pair could be drawn.
    observed_reservations = set(groups["T30"]["cal"])
    for plan in plans.values():
        for stage in ("cal", "holdout"):
            observed_reservations.update(pair["episode"] for pair in plan[stage])
    require(len(observed_reservations) == 50, "selected-pair reservation coverage mismatch")
    declaration_only = reserved - observed_reservations
    require(len(declaration_only) == 1, "declaration-only reservation count mismatch")
    private = {
        "schema": "slt-lsa-historical-reservation-roles-v1",
        "source_revision": REVISION, "source_annotation_sha256": ANNOTATION_SHA256,
        "verified_plan_sha256": digests,
        "groups": {name: {stage: sorted(values) for stage, values in parts.items()} for name, parts in groups.items()},
        "planned_clip_ids": {
            name: {stage: [row["id"] for pair in pairs for row in pair["members"]] for stage, pairs in plan.items()}
            for name, plan in plans.items()
        },
        "recording_roles": {key: roles[key] for key in sorted(train_groups)},
        "reservation_reasons": {key: sorted(reasons[key]) for key in sorted(reserved)},
        "declaration_only_reserved_recordings": sorted(declaration_only),
        "unknown_recordings": [], "allowed_recordings": [],
    }
    sources = {}
    for name, source in EXECUTION_SOURCES.items():
        sources[name] = {**source,
            "source_url": f"https://github.com/GatDeguin/repos_train/blob/{source['commit']}/{source['script']}",
            "run_url": f"https://github.com/GatDeguin/repos_train/actions/runs/{source['run']}",
        }
    public = {
        "schema": "slt-lsa-reservation-set-cover-v2", "date": "2026-12-03",
        "source_revision": REVISION, "source_annotation_sha256": ANNOTATION_SHA256,
        "selector_sha256": SELECTOR_SHA256,
        "audit_script_sha256": sha256(Path(__file__).read_bytes()),
        "verified_plan_sha256": digests, "source_execution": sources,
        "catalog_train": len(train), "train_recordings": len(train_groups), "eligible_train": len(rows),
        "reservation_union_recordings": len(reserved), "selected_pair_reservation_recordings": len(observed_reservations),
        "declaration_only_reserved_recordings": len(declaration_only),
        "allowed_recordings": 0, "allowed_clips": 0, "steps": steps,
        "complete_for_conservative_denial": True, "complete_global_history": False,
        "scope": "Metadata-only replay under the global union of whole-recording historical CAL/holdout reservations. No poses, fitting, or semantic assessment.",
        "reason": "A verified subset of declared historical reservations already covers every official TRAIN recording. Additional unresolved history cannot create permitted rows.",
        "decision": "Global conservative acquisition manifest remains empty. A separately declared lineage-specific historical FIT diagnostic is outside this policy's scope and does not become independent validation.",
        "new_geometry_acquired": False, "model_trained": False, "promotion": False,
    }
    manifest = {
        "schema": "slt-lsa-original-pose-training-manifest-v1",
        "source_revision": REVISION, "source_annotation_sha256": ANNOTATION_SHA256,
        "purpose": "conservative_historical_global_union", "rows": [],
        "status": "blocked_empty_after_recording_reservation_union", "ready_for_acquisition": False,
        "allowed_recording_count": 0, "allowed_clip_count": 0,
        "verified_plan_sha256": digests, "complete_for_conservative_denial": True,
        "globally_unseen": False, "training_admitted_by_this_manifest": False,
    }
    return public, private, manifest


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def write_private_json(path: Path, data: dict) -> None:
    require(not path.resolve().is_relative_to(REPO), "private output file must resolve outside the repository")
    write_json(path, data)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--private-out", required=True, type=Path, help="Private directory outside this Git repository")
    parser.add_argument("--public-out", type=Path, default=REPO / "research/T73_RESERVATION_AUDIT.json")
    args = parser.parse_args(argv)
    destination = private_directory(args.private_out)
    public, private, manifest = reconstruct(args.annotations)
    destination.mkdir(parents=True, exist_ok=True)
    write_private_json(destination / "historical_roles_replayed.json", private)
    write_private_json(destination / "manifest_train_only_conservative.json", manifest)
    args.public_out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.public_out, public)
    print(json.dumps({
        "reservation_union_recordings": public["reservation_union_recordings"],
        "allowed_recordings": public["allowed_recordings"], "allowed_clips": public["allowed_clips"],
        "verified_plan_sha256": public["verified_plan_sha256"],
        "complete_for_conservative_denial": True,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
