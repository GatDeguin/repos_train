#!/usr/bin/env python3
"""Independently audit a completed T41 artifact with NumPy and the stdlib.

No T41 modules, PyTorch, network access, source poses or captions are used.
This verifies recorded identities and arithmetic, not model reinference or
linguistic understanding. Exit 0 means the available artifact checks passed;
exit 1 means an inconsistency, missing result, or unreadable input was found.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import zipfile

import numpy as np

VIEWS = ("fixed48", "physical16")
ARMS = ("visual", "nuisance")
EPOCHS, BATCH, PAIR_BATCH = 6, 16, 4
EPS = np.float32(1e-6)
DIGEST = re.compile(r"[0-9a-f]{64}\Z")
LIMITATIONS = [
    "No model reinference, forward pass, retraining, pose reading or semantic adjudication was performed.",
    "Pose identity is checked against the frozen parent's receipts; source bytes are not independently downloaded.",
    "Matrix strict/assigned decisions and top-k hit counts are recomputed; exported top-k rankings cannot be tied to model logits without reinference.",
    "Full lexical logits are absent: lexical_both is checked for type and aggregation only, not reconstructed from word evidence.",
    "Minimum recorded CAL loss and checkpoint identity are checked; CAL loss itself cannot be recomputed without predictions.",
    "Recorded schedules are checked for equal planned exposure; optimizer execution and freeze-before-DEV chronology cannot be proven from these files alone.",
    "The >=3 FIT-recordings content-vocabulary rule cannot be reconstructed from aggregated FIT document frequency alone.",
    "The reused DEV and descriptive bootstrap do not constitute a new blind evaluation or evidence of linguistic comprehension.",
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode()


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key: " + str(key))
        result[key] = value
    return result


def json_bytes(raw):
    def invalid_constant(value):
        raise ValueError("non-finite JSON value: " + value)
    return json.loads(raw, object_pairs_hook=_unique_object,
                      parse_constant=invalid_constant)


def is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def close(actual, expected, atol=2e-12, rtol=2e-12):
    return finite_number(actual) and math.isclose(float(actual), float(expected),
                                                  abs_tol=atol, rel_tol=rtol)


def temporal_indices(frames, fps, view):
    """Independent nearest-source-frame construction from receipt clocks."""
    if not is_integer(frames) or frames < 1 or not finite_number(fps) or fps <= 0:
        raise ValueError("invalid receipt frame count or fps")
    if view == "fixed48":
        return [round(i * (frames - 1) / 47) for i in range(48)]
    span = (frames - 1) / fps
    ticks = math.floor(float(np.nextafter(span * 16, math.inf)))
    return sorted({0, frames - 1} | {
        min(frames - 1, max(0, round(k * fps / 16))) for k in range(ticks + 1)
    })


def tensor_header(raw):
    """Validate safetensors structure and return metadata and payload offset."""
    if len(raw) < 8:
        raise ValueError("truncated safetensors prefix")
    size = struct.unpack("<Q", raw[:8])[0]
    if not 2 <= size <= min(16 * 1024 * 1024, len(raw) - 8):
        raise ValueError("invalid safetensors header length")
    header = json_bytes(raw[8:8 + size])
    if not isinstance(header, dict):
        raise ValueError("safetensors header is not an object")
    widths = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8,
              "I32": 4, "I16": 2, "I8": 1, "U64": 8, "U32": 4,
              "U16": 2, "U8": 1, "BOOL": 1}
    spans, signature = [], {}
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        shape, dtype, offsets = tensor["shape"], tensor["dtype"], tensor["data_offsets"]
        if not isinstance(shape, list) or any(not is_integer(i) or i < 0 for i in shape):
            raise ValueError("invalid tensor shape: " + name)
        if dtype not in widths or len(offsets) != 2 or any(not is_integer(i) for i in offsets):
            raise ValueError("invalid tensor dtype/offsets: " + name)
        start, end = offsets
        if start < 0 or end < start or end > len(raw) - 8 - size:
            raise ValueError("tensor offsets out of bounds: " + name)
        if end - start != math.prod(shape) * widths[dtype]:
            raise ValueError("tensor byte count disagrees with shape: " + name)
        spans.append((start, end, name))
        signature[name] = {"dtype": dtype, "shape": shape}
    cursor = 0
    for start, end, name in sorted(spans):
        if start != cursor:
            raise ValueError("tensor payload gap or overlap: " + name)
        cursor = end
    if cursor != len(raw) - 8 - size:
        raise ValueError("unreferenced safetensors payload")
    return header, signature, 8 + size


class Audit:
    def __init__(self, directory, parent_zip, output):
        self.directory = Path(directory).resolve()
        self.parent_zip = Path(parent_zip).resolve()
        self.output = Path(output).resolve()
        self.checks = 0
        self.errors = []
        self.details = {}
        self.phase = "initialization"
        self.cache = {}

    def check(self, condition, message):
        self.checks += 1
        if not condition:
            self.errors.append({"phase": self.phase, "message": message})
        return bool(condition)

    def require(self, condition, message):
        if not self.check(condition, message):
            raise ValueError(message)

    def read(self, name):
        if name not in self.cache:
            self.cache[name] = json_bytes((self.directory / name).read_bytes())
        return self.cache[name]

    def compare_mapping(self, actual, expected, context):
        self.check(set(actual) == set(expected), context + ": keys differ")
        for key, want in expected.items():
            got = actual.get(key)
            same = close(got, want) if isinstance(want, float) else got == want
            self.check(same, context + ": " + key + " differs")

    def manifest(self):
        self.phase = "manifest"
        self.require(self.directory.is_dir(), "audit directory is absent")
        manifest = self.read("SHA256SUMS.json")
        self.require(isinstance(manifest, dict) and manifest, "empty or invalid SHA256SUMS")
        actual = set()
        for path in self.directory.iterdir():
            if path == self.output:
                continue
            self.check(not path.is_symlink(), "symlink in audit artifact: " + path.name)
            if path.is_file() and path.name != "SHA256SUMS.json":
                actual.add(path.name)
            elif path.is_dir():
                self.check(False, "unexpected subdirectory in flat audit artifact: " + path.name)
        self.check(actual == set(manifest), "manifest coverage differs from artifact files")
        for name, expected in manifest.items():
            self.require(isinstance(name, str) and Path(name).name == name and name not in (".", ".."),
                         "unsafe manifest filename")
            self.check(isinstance(expected, str) and bool(DIGEST.fullmatch(expected)),
                       name + ": malformed SHA-256")
            path = self.directory / name
            self.require(path.is_file() and not path.is_symlink(), name + ": file absent or symlink")
            self.check(file_digest(path) == expected, name + ": SHA-256 mismatch")
        self.check("failure.json" not in actual, "artifact contains failure.json")
        self.details["manifest_files"] = len(manifest)
        self.details["manifest_sha256"] = file_digest(self.directory / "SHA256SUMS.json")

    def parent(self):
        self.phase = "parent"
        wanted = ("frozen.json", "protocol.json", "vocab.json", "continuous.safetensors",
                  "fit_acquisition.json", "cal_acquisition.json", "dev_acquisition.json", "dev_report.json")
        self.parent_raw = {}
        with zipfile.ZipFile(self.parent_zip) as archive:
            for name in wanted:
                matches = [i for i in archive.namelist() if i.rsplit("/", 1)[-1] == name]
                self.require(len(matches) == 1, "parent ZIP: missing/ambiguous " + name)
                self.parent_raw[name] = archive.read(matches[0])
        self.parent_data = {n: json_bytes(raw) for n, raw in self.parent_raw.items() if n.endswith(".json")}
        frozen = self.parent_data["frozen.json"]
        self.check(digest(self.parent_raw["protocol.json"]) == frozen["protocol_sha256"], "parent protocol hash")
        self.check(digest(self.parent_raw["vocab.json"]) == frozen["T31_vocabulary_sha256"], "parent vocabulary hash")
        self.check(digest(self.parent_raw["continuous.safetensors"]) == frozen["models"]["continuous"]["sha256"],
                   "parent continuous checkpoint hash")
        _, self.parent_signature, _ = tensor_header(self.parent_raw["continuous.safetensors"])
        self.vocab = self.read("vocab.json")
        self.check(self.vocab == self.parent_data["vocab.json"], "T41 vocabulary/order/IDF differs from parent")
        self.nw = len(self.vocab["words"])
        self.check(len(set(self.vocab["words"])) == self.nw, "duplicate vocabulary entries")
        self.parent_pairs = {}
        self.expected = {"fit": {r["id"]: r for r in self.parent_data["fit_acquisition.json"]
                                 if r["status"] == "admitted"}}
        self.check(len(self.expected["fit"]) == frozen["fit_count"] == 4150, "parent FIT count")
        for stage, count in (("cal", 72), ("dev", 119)):
            pairs = [r for r in self.parent_data[stage + "_acquisition.json"] if r["status"] == "admitted"]
            self.check(len(pairs) == count, "parent " + stage + " pair count")
            self.parent_pairs[stage] = pairs
            expected = {}
            for pair in pairs:
                self.require(len(pair["members"]) == len(pair["files"]) == 2, "malformed parent pair")
                for member, receipt in zip(pair["members"], pair["files"]):
                    self.check(member["id"] == receipt["id"], "parent receipt/member ID mismatch")
                    self.check(member["id"] not in expected, "reused parent panel clip")
                    expected[member["id"]] = {**receipt, "episode": pair["episode"]}
            self.expected[stage] = expected
        parent_rows = self.parent_data["dev_report.json"]["rows"]
        self.gold = {}
        for row in parent_rows:
            pair_ids = tuple(m["id"] for m in row["receipt"]["members"])
            self.require(pair_ids not in self.gold, "duplicate parent report pair")
            self.gold[pair_ids] = {"episode": row["receipt"]["episode"],
                                   "references": row["reference_indices"], "supported": row["support"]}
        self.pair_order = [tuple(m["id"] for m in p["members"]) for p in self.parent_pairs["dev"]]
        self.check(list(self.gold) == self.pair_order, "parent DEV report/acquisition order mismatch")
        self.details["parent_zip_sha256"] = file_digest(self.parent_zip)
        self.details["vocabulary_size"] = self.nw

    def receipts(self):
        self.phase = "cohorts_and_receipts"
        self.protocol = self.read("protocol.json")
        self.cohort = self.read("cohort.json")
        self.frozen = self.read("frozen.json")
        declared_seeds = self.protocol["seeds"]
        self.require(isinstance(declared_seeds, list) and declared_seeds and
                     all(is_integer(s) and s >= 0 for s in declared_seeds) and
                     len(declared_seeds) == len(set(declared_seeds)), "invalid declared seed list")
        self.seeds = tuple(declared_seeds)
        self.details["seeds"] = declared_seeds
        self.details["expected_models"] = len(self.seeds) * len(VIEWS) * len(ARMS)
        self.check(self.protocol["parent_frozen_sha256"] == digest(self.parent_raw["frozen.json"]), "wrong parent frozen hash")
        pp = self.parent_data["protocol.json"]
        self.check(self.protocol["source_revision"] == pp["revision"], "source revision differs")
        self.check(self.protocol["annotation_sha256"] == pp["annotation_sha256"], "annotation hash differs")
        for key, expected in (("views", list(VIEWS)), ("arms", list(ARMS)),
                              ("epochs", EPOCHS), ("batch", BATCH), ("pair_batch", PAIR_BATCH),
                              ("fit_planned", 4150), ("cal_pairs", 72), ("dev_pairs", 119)):
            self.check(self.protocol[key] == expected, "protocol " + key + " differs from T41 contract")
        self.accepted = {}
        self.step_counts = {}
        for stage in ("fit", "cal", "dev"):
            rows = self.read(stage + "_acquisition.json")
            ids = [r["id"] for r in rows]
            self.check(len(ids) == len(set(ids)), stage + ": duplicate acquisition IDs")
            self.check(set(ids) == set(self.expected[stage]), stage + ": attempted IDs differ from parent")
            accepted = {}
            for row in rows:
                clip = row["id"]
                self.require(clip in self.expected[stage], stage + ": unknown clip " + clip)
                parent = self.expected[stage][clip]
                self.check(row["expected_sha256"] == parent["sha256"], clip + ": expected source hash differs")
                self.check(row["split"] == ("dev" if stage == "dev" else "train"), clip + ": split mismatch")
                self.check(row["episode"] == parent["episode"], clip + ": recording mismatch")
                self.check(row["status"] in ("admitted", "rejected"), clip + ": invalid status")
                if row["status"] != "admitted":
                    continue
                accepted[clip] = row
                for field in ("sha256", "frames", "fps", "bytes"):
                    self.check(row[field] == parent[field], clip + ": source " + field + " differs")
                self.check(bool(DIGEST.fullmatch(row["cache_sha256"])), clip + ": invalid cache digest")
                self.check(finite_number(row["source_manual_support"]) and 0 <= row["source_manual_support"] <= 1,
                           clip + ": invalid source support")
                for view in VIEWS:
                    indices = temporal_indices(row["frames"], row["fps"], view)
                    sampled = row["views"][view]
                    self.check(sampled["sampled_frames"] == len(indices), clip + ": wrong sampled frame count for " + view)
                    self.check(sampled["distinct_sampled_frames"] == len(set(indices)), clip + ": wrong unique frame count")
                    self.check(sampled["duplicate_samples"] == len(indices) - len(set(indices)), clip + ": wrong duplicate count")
                    self.check(sampled["first_and_last_retained"] is True, clip + ": endpoint not retained")
                    self.step_counts[clip, view] = len(indices)
            self.accepted[stage] = accepted
            if stage == "fit":
                self.check(len(accepted) >= math.ceil(.98 * 4150), "FIT recovery below 98%")
            else:
                self.check(set(accepted) == set(self.expected[stage]), stage + ": incomplete frozen panel")
        fit, cal, dev = (set(self.accepted[s]) for s in ("fit", "cal", "dev"))
        self.check(not (fit & cal or fit & dev or cal & dev), "overlapping split/cohort IDs")
        self.check(self.cohort["fit_ids"] == sorted(fit), "cohort FIT IDs differ from accepted receipts")
        for stage in ("cal", "dev"):
            expected_order = [m["id"] for p in self.parent_pairs[stage] for m in p["members"]]
            self.check(self.cohort[stage + "_ids"] == expected_order, stage + ": cohort pair ordering differs")
        cal_episodes = sorted({p["episode"] for p in self.parent_pairs["cal"]})
        self.check(self.cohort["cal_episodes"] == cal_episodes, "CAL recording identities differ")
        self.check(not ({r["episode"] for r in self.accepted["fit"].values()} & set(cal_episodes)), "FIT contains CAL recording")
        self.check(not ({r["episode"] for r in self.accepted["dev"].values()} &
                        {r["episode"] for s in ("fit", "cal") for r in self.accepted[s].values()}), "DEV recording overlaps TRAIN")
        self.content = self.cohort["content_indices"]
        self.require(isinstance(self.content, list) and all(is_integer(i) and 0 <= i < self.nw for i in self.content),
                     "invalid content-vocabulary index")
        self.check(len(self.content) >= 100 and self.content == sorted(set(self.content)), "invalid content vocabulary size/order")
        df = np.asarray(self.cohort["fit_document_frequency"], dtype=np.float32)
        self.require(df.shape == (self.nw,) and np.isfinite(df).all(), "invalid FIT document frequencies")
        self.check(bool(((df >= 0) & (df <= len(fit)) & (df == np.rint(df))).all()), "FIT document frequency out of range")
        self.check(all(6 <= df[i] <= .12 * len(fit) for i in self.content), "content vocabulary violates frequency filter")
        probability = np.clip(df / len(fit), .001, .999)
        expected_prior = np.log(probability / (1 - probability))
        expected_weight = np.clip(np.sqrt((len(fit) - df) / np.maximum(df, 1)), 1, 10)
        self.prior = np.asarray(self.cohort["prior"], dtype=np.float32)
        weights = np.asarray(self.cohort["positive_weight"], dtype=np.float32)
        self.check(self.prior.shape == (self.nw,) and np.allclose(self.prior, expected_prior, rtol=2e-6, atol=2e-6), "prior inconsistent with FIT document frequencies")
        self.check(weights.shape == (self.nw,) and np.allclose(weights, expected_weight, rtol=2e-6, atol=2e-6), "positive weights inconsistent with FIT frequencies")
        for filename, key in (("protocol.json", "protocol_sha256"), ("cohort.json", "cohort_sha256"), ("schedules.json", "schedule_file_sha256")):
            self.check(file_digest(self.directory / filename) == self.frozen[key], "frozen " + key + " mismatch")
        self.check(self.frozen["dev_acquired"] is False and self.frozen["test_acquired"] is False, "freeze declaration invalid")
        engineering = self.read("engineering_tests.json")
        self.check(engineering["tests"] >= 20 and engineering["failures"] == engineering["errors"] == engineering["skipped"] == 0,
                   "recorded engineering gate did not pass without skips")
        self.details["cohorts"] = {s: {"attempted": len(self.expected[s]), "admitted": len(self.accepted[s])} for s in self.accepted}
        # These fingerprints allow separate seed runs to be combined only when
        # their actual admitted data, reference ordering and fit settings match.
        identity = {
            "parent_frozen_sha256": digest(self.parent_raw["frozen.json"]),
            "vocabulary_sha256": digest(canonical(self.vocab)),
            "cohort_sha256": digest(canonical(self.cohort)),
            "content_indices_sha256": digest(canonical(self.content)),
            "fit_prior_sha256": digest(canonical(self.cohort["prior"])),
            "dev_references_sha256": digest(canonical([
                {"ids": list(ids), **self.gold[ids]} for ids in self.pair_order
            ])),
            "training_settings_sha256": digest(canonical({
                k: self.protocol[k] for k in
                ("views", "arms", "epochs", "batch", "pair_batch", "learning_rate",
                 "source_revision", "annotation_sha256", "parent_frozen_sha256",
                 "physical_features", "views_definition", "normalization", "selection")
            })),
        }
        for stage, admitted in self.accepted.items():
            identity[stage + "_source_identity_sha256"] = digest(canonical([
                {k: admitted[clip][k] for k in ("id", "episode", "split", "sha256", "frames", "fps")}
                for clip in sorted(admitted)
            ]))
        self.details["cross_run_identity"] = identity

    def schedules_and_models(self):
        self.phase = "schedules_and_models"
        schedules = self.read("schedules.json")
        self.check(set(schedules) == set(map(str, self.seeds)), "schedule seed set")
        fit_pairs = self.cohort["fit_pairs"]
        self.require(len(fit_pairs) >= 350, "fewer than 350 auxiliary FIT pairs")
        fit = set(self.accepted["fit"])
        for pair in fit_pairs:
            self.require(len(pair) == 2 and pair[0] != pair[1] and set(pair) <= fit, "invalid auxiliary FIT pair")
        self.labels = [f"s{s}_{v}_{a}" for s in self.seeds for v in VIEWS for a in ARMS]
        models = self.frozen["models"]
        self.check(set(models) == set(self.labels), "model set differs from declared seeds x two views x two arms")
        self.check(self.read("training_checkpoint.json") == models, "training checkpoint differs from frozen models")
        schedules_sha, counts, first_ids = {}, {}, None
        for seed in self.seeds:
            agenda = schedules[str(seed)]
            self.require(len(agenda) == EPOCHS, "wrong number of scheduled epochs")
            schedules_sha[seed] = digest(canonical(agenda))
            counts[seed] = {v: 0 for v in VIEWS}
            for epoch in agenda:
                clip_ids = [clip for batch in epoch for clip in batch["clips"]]
                self.check(len(clip_ids) == self.cohort["fit_labeled_count"] and len(clip_ids) == len(set(clip_ids)), "scheduled FIT epoch coverage/duplication")
                self.check(set(clip_ids) <= fit, "scheduled clip is outside common FIT")
                if first_ids is None:
                    first_ids = set(clip_ids)
                self.check(set(clip_ids) == first_ids, "different FIT clip exposure across epochs/seeds")
                for j, batch in enumerate(epoch):
                    size = len(batch["clips"])
                    self.check(1 <= size <= BATCH and (j == len(epoch) - 1 or size == BATCH), "invalid real batch size")
                    self.require(len(batch["pairs"]) == PAIR_BATCH and all(is_integer(i) and 0 <= i < len(fit_pairs) for i in batch["pairs"]), "invalid auxiliary pair schedule")
                    exposed = batch["clips"] + [c for i in batch["pairs"] for c in fit_pairs[i]]
                    for view in VIEWS:
                        counts[seed][view] += sum(self.step_counts[c, view] for c in exposed)
        model_details = {}
        for label in self.labels:
            spec = models[label]
            seed, view, arm = spec["seed"], spec["view"], spec["arm"]
            self.check(label == f"s{seed}_{view}_{arm}", label + ": identity mismatch")
            self.check(spec["epochs"] == EPOCHS and spec["schedule_sha256"] == schedules_sha[seed], label + ": schedule mismatch")
            self.check(spec["processed_training_frames"] == counts[seed][view], label + ": planned exposure/frame count mismatch")
            self.check(self.read(label + "_frozen.json") == spec, label + ": individual frozen receipt differs")
            history = spec["history"]
            self.require(len(history) == EPOCHS and [r["epoch"] for r in history] == list(range(1, EPOCHS + 1)), label + ": incomplete epoch history")
            self.require(all(finite_number(r["cal_loss"]) and r["cal_loss"] >= 0 for r in history), label + ": invalid CAL loss")
            for row in history:
                self.check(row["pairs"] == 72 and row["clips"] == 144, label + ": CAL panel count in history")
                self.check(finite_number(row["training_loss"]), label + ": nonfinite recorded training loss")
            best = min(history, key=lambda r: (r["cal_loss"], r["epoch"]))["epoch"]
            self.check(spec["best_epoch"] == best, label + ": not minimum recorded CAL loss/earliest tie")
            checkpoint = self.directory / (label + ".safetensors")
            self.check(file_digest(checkpoint) == spec["sha256"], label + ": checkpoint SHA-256 mismatch")
            raw = checkpoint.read_bytes()
            header, signature, start = tensor_header(raw)
            self.check(signature == self.parent_signature, label + ": checkpoint tensor layout differs from T34")
            prior_header = header["prior"]
            self.require(prior_header["dtype"] == "F32" and prior_header["shape"] == [self.nw], label + ": prior tensor format")
            a, b = prior_header["data_offsets"]
            saved_prior = np.frombuffer(raw[start + a:start + b], dtype="<f4")
            self.check(np.array_equal(saved_prior, self.prior), label + ": checkpoint prior differs from common FIT prior")
            model_details[label] = {"best_epoch": best, "schedule_sha256": schedules_sha[seed], "planned_training_frames": counts[seed][view], "checkpoint_sha256": spec["sha256"]}
        self.details["models"] = model_details

    def report(self, name):
        report = self.read(name)
        rows = report["rows"]
        self.require(len(rows) == 119, name + ": DEV must contain 119 pairs")
        self.check([tuple(r["ids"]) for r in rows] == self.pair_order, name + ": pair IDs/order differ from parent")
        totals = {"pairs": len(rows), "clips": 2 * len(rows), "supported_pairs": 0,
                  "strict": 0, "assigned": 0, "lexical_both": 0, "top5_hits": 0,
                  "top5_slots": 10 * len(rows), "top1_hits": 0, "content_top5_hits": 0,
                  "content_top5_slots": 10 * len(rows), "content_top1_hits": 0}
        by_episode = {}
        for row in rows:
            pair_ids = tuple(row["ids"])
            self.require(pair_ids in self.gold, name + ": unknown pair")
            gold = self.gold[pair_ids]
            label = name + ": " + pair_ids[0]
            self.check(row["episode"] == gold["episode"], label + ": recording differs from parent")
            self.check(row["reference_indices"] == gold["references"], label + ": reference indices differ from parent")
            refs = [set(r) for r in gold["references"]]
            self.require(all(all(is_integer(i) and 0 <= i < self.nw for i in r) for r in gold["references"]), "invalid parent reference index")
            supported = bool(refs[0] - refs[1]) and bool(refs[1] - refs[0])
            self.check(row["supported"] is supported and gold["supported"] is supported, label + ": lexical support mismatch")
            matrix = np.asarray(row["matrix"], dtype=np.float32)
            self.require(matrix.shape == (2, 2) and np.isfinite(matrix).all(), label + ": invalid score matrix")
            self.check(bool((np.abs(matrix) <= 1.00001).all()), label + ": normalized score outside [-1,1]")
            a, b, c, d = matrix.ravel()
            strict = supported and bool(min(a - b, a - c, d - b, d - c) > EPS)
            assigned = supported and bool(a + d - b - c > EPS)
            self.check(row["strict"] is strict, label + ": strict does not match matrix/EPS")
            self.check(row["assigned"] is assigned, label + ": assignment does not match matrix/EPS")
            self.check(type(row["lexical_both"]) is bool, label + ": lexical_both is not Boolean")
            self.check(supported or row["lexical_both"] is False, label + ": unsupported lexical_both")
            vals = {"strict": int(strict), "top5_hits": 0, "content_top5_hits": 0, "content_top1_hits": 0}
            totals["supported_pairs"] += int(supported)
            totals["strict"] += int(strict)
            totals["assigned"] += int(assigned)
            totals["lexical_both"] += int(row["lexical_both"])
            for prefix in ("", "content_"):
                predictions = row[prefix + "top5"]
                self.require(len(predictions) == 2 and all(len(p) == 5 for p in predictions), label + ": invalid top5 shape")
                hit_counts, first_hits = [], []
                for side, indices in enumerate(predictions):
                    self.require(all(is_integer(i) and 0 <= i < self.nw for i in indices), label + ": top5 index outside vocabulary")
                    self.check(len(set(indices)) == 5, label + ": duplicate top5 index")
                    if prefix:
                        self.check(set(indices) <= set(self.content), label + ": content prediction outside fixed content vocabulary")
                    hit_counts.append(sum(i in refs[side] for i in indices))
                    first_hits.append(int(indices[0] in refs[side]))
                self.check(row[prefix + "top5_hits"] == hit_counts, label + ": top5 hit counts inconsistent with references")
                self.check(row[prefix + "top1_hits"] == first_hits, label + ": top1 hits inconsistent with references")
                totals[prefix + "top5_hits"] += sum(hit_counts)
                totals[prefix + "top1_hits"] += sum(first_hits)
                vals[prefix + "top5_hits"] = sum(hit_counts)
                if prefix:
                    vals["content_top1_hits"] = sum(first_hits)
                if name == "frequency_dev.json":
                    universe = np.asarray(self.content if prefix else list(range(self.nw)))
                    threshold = np.partition(self.prior[universe], -5)[-5]
                    for indices in predictions:
                        scores = self.prior[indices]
                        self.check(bool((scores[:-1] >= scores[1:]).all() and (scores >= threshold).all()), "frequency ranking inconsistent with recorded FIT prior")
            episode = by_episode.setdefault(gold["episode"], {"pairs": 0, "strict": 0, "top5_hits": 0, "content_top5_hits": 0, "content_top1_hits": 0})
            episode["pairs"] += 1
            for key in vals:
                episode[key] += vals[key]
            if name == "frequency_dev.json":
                self.check(bool((matrix == 0).all()), "frequency report has nonzero evidence matrix")
        by_episode = dict(sorted(by_episode.items()))
        totals["macro_strict"] = float(np.mean([r["strict"] / r["pairs"] for r in by_episode.values()]))
        self.compare_mapping(report["summary"], totals, name + " summary")
        self.check(set(report["by_episode"]) == set(by_episode), name + ": recording set mismatch")
        for episode, expected in by_episode.items():
            self.compare_mapping(report["by_episode"].get(episode, {}), expected, name + " recording " + episode)
        return {"summary": totals, "by_episode": by_episode}

    def reports_and_comparison(self):
        self.phase = "dev_reports"
        expected_names = []
        for label in self.labels:
            arm = self.frozen["models"][label]["arm"]
            kinds = ("original", "zero", "static", "shuffle", "reverse") if arm == "visual" else ("zero",)
            expected_names.extend(label + "_" + kind + "_dev.json" for kind in kinds)
        expected_names.append("frequency_dev.json")
        actual = {p.name for p in self.directory.glob("*_dev.json")}
        self.check(actual == set(expected_names), "DEV report set differs from expected 12 reports per seed plus frequency")
        self.recomputed = {name: self.report(name) for name in expected_names}
        self.details["dev_reports"] = len(expected_names)
        self.details["dev_pairs_per_report"] = 119
        self.details["dev_clips_per_report"] = 238
        self.phase = "comparison"
        comparison = self.read("comparison.json")
        self.check(set(comparison) == set(map(str, self.seeds)), "comparison seed set")
        recomputed_comparison = {}
        for seed in self.seeds:
            def get(view, arm="visual", kind="original"):
                return self.recomputed[f"s{seed}_{view}_{arm}_{kind}_dev.json"]
            fixed, variable = get("fixed48"), get("physical16")
            per_episode = []
            for episode, fr in fixed["by_episode"].items():
                vr = variable["by_episode"][episode]
                per_episode.append({"episode": episode, "pairs": fr["pairs"],
                    "strict_difference": vr["strict"] - fr["strict"],
                    "strict_rate_difference": (vr["strict"] - fr["strict"]) / fr["pairs"],
                    "content_top5_difference": vr["content_top5_hits"] - fr["content_top5_hits"]})
            delta = np.array([r["strict_rate_difference"] for r in per_episode])
            rng = np.random.default_rng(411900)
            bootstrap = delta[rng.integers(0, len(delta), (10000, len(delta)))].mean(1)
            interval = np.quantile(bootstrap, [.025, .975]).tolist()
            table = {"fixed48_visual": fixed["summary"], "physical16_visual": variable["summary"],
                     "fixed48_same_model_zero": get("fixed48", kind="zero")["summary"],
                     "physical16_same_model_zero": get("physical16", kind="zero")["summary"],
                     "fixed48_trained_nuisance": get("fixed48", "nuisance", "zero")["summary"],
                     "physical16_trained_nuisance": get("physical16", "nuisance", "zero")["summary"]}
            current = comparison[str(seed)]
            self.check(current["by_episode"] == per_episode, "comparison per-recording differences for seed " + str(seed))
            self.check(set(current["table"]) == set(table), "comparison table rows")
            for label, expected in table.items():
                self.compare_mapping(current["table"].get(label, {}), expected, f"comparison {seed} {label}")
            expected = {"strict_difference": variable["summary"]["strict"] - fixed["summary"]["strict"],
                        "content_top5_difference": variable["summary"]["content_top5_hits"] - fixed["summary"]["content_top5_hits"],
                        "macro_strict_difference": float(delta.mean())}
            for key, value in expected.items():
                self.check(close(current[key], value), f"comparison {seed}: {key}")
            self.check(np.allclose(current["descriptive_recording_bootstrap_95"], interval, atol=2e-12, rtol=2e-12), f"comparison {seed}: bootstrap interval")
            recomputed_comparison[str(seed)] = {**expected, "descriptive_recording_bootstrap_95": interval, "table": table, "by_episode": per_episode}
        self.details["recomputed_comparison"] = recomputed_comparison
        self.comparison = comparison

    def summary(self):
        self.phase = "summary"
        summary = self.read("summary.json")
        self.check(summary["status"] == "completed", "summary is not completed")
        self.check(summary["comparison"] == self.comparison, "summary embeds a different comparison")
        self.compare_mapping(summary["frequency"], self.recomputed["frequency_dev.json"]["summary"], "summary frequency")
        for key, expected in (("fit_admitted", len(self.accepted["fit"])), ("fit_planned", 4150),
                              ("cal_clips", 144), ("dev_clips", 238), ("dev_pairs", 119),
                              ("models_trained", len(self.labels)), ("content_vocabulary", len(self.content)), ("seeds", list(self.seeds))):
            self.check(summary[key] == expected, "summary " + key + " mismatch")
        self.check(summary["test_acquired_or_evaluated"] is False, "summary TEST declaration")
        records = [r for stage in self.accepted.values() for r in stage.values()]
        native_frames = sum(r["frames"] for r in records)
        self.check(summary["native_frames"] == native_frames, "summary source frame total")
        for view in VIEWS:
            indices = [temporal_indices(r["frames"], r["fps"], view) for r in records]
            lengths = [len(i) for i in indices]
            distinct = sum(len(set(i)) for i in indices)
            expected = {"sampled_steps": sum(lengths), "unique_source_frames": distinct,
                        "median_steps": float(np.median(lengths)), "min_steps": min(lengths),
                        "max_steps": max(lengths), "unique_source_fraction": distinct / native_frames}
            self.compare_mapping(summary["sampling"][view], expected, "summary sampling " + view)
        self.details["scope"] = "Artifact identity, cohort, checkpoint structure, recorded selection and independently recomputed report arithmetic; no reinference."

    def run(self):
        stopped = None
        try:
            self.manifest()
            self.parent()
            self.receipts()
            self.schedules_and_models()
            self.reports_and_comparison()
            self.summary()
        except Exception as exc:
            stopped = {"phase": self.phase, "type": type(exc).__name__, "message": str(exc)}
            self.errors.append({"phase": self.phase, "message": "verification stopped: " + str(exc)})
        result = {"verifier": "verify_t41_artifact.py", "version": 1,
                  "verifier_sha256": file_digest(__file__),
                  "verified_at_utc": datetime.now(timezone.utc).isoformat(),
                  "audit_directory": str(self.directory), "parent_zip": str(self.parent_zip),
                  "status": "passed" if not self.errors else "failed", "checks": self.checks,
                  "error_count": len(self.errors), "errors": self.errors,
                  "stopped": stopped, "limitations": LIMITATIONS, **self.details}
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"status": result["status"], "checks": self.checks,
                          "error_count": len(self.errors), "stopped": stopped,
                          "output": str(self.output)}, ensure_ascii=False))
        return 0 if not self.errors else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, type=Path, help="Directory containing completed T41 audit files")
    parser.add_argument("--parent-zip", required=True, type=Path, help="Frozen T34 continuous audit ZIP")
    parser.add_argument("--out", required=True, type=Path, help="Verification JSON, preferably outside --audit")
    args = parser.parse_args()
    output = args.out.resolve()
    if output == args.parent_zip.resolve() or output == args.audit.resolve():
        parser.error("--out must be a separate verification file")
    if output.parent == args.audit.resolve():
        try:
            manifest = json_bytes((args.audit / "SHA256SUMS.json").read_bytes())
        except (OSError, ValueError):
            manifest = {}
        if output.name in manifest or output.name == "SHA256SUMS.json":
            parser.error("--out must not overwrite an audited artifact file")
    return Audit(args.audit, args.parent_zip, args.out).run()


if __name__ == "__main__":
    sys.exit(main())
