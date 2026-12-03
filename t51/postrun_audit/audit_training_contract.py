"""Audit T51 training evidence with stdlib and NumPy only.

The public API is ``audit_training(extract_dir) -> dict``. It reads an explicit
allowlist of training metadata plus the six direct-model safetensors. It never
opens captions, private_predictions.json, source caches, or DEV/TEST receipts.
Failures are AssertionError with fixed, nonprivate messages. PASS means exported
training contracts agree; it is not a completion, inference, or metric rerun.

Run ``python audit_training_contract.py --selftest`` for synthetic checks only.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import pathlib
import re
import struct
import sys
import tempfile

import numpy as np


PRODUCER_COMMIT = "e5b82fc3a8f65728b4c029cc2554be23a82adb0a"
IMPLEMENTATION_SHA256 = {
    "t51_direct_translation.py": "9b0f510937d48eeafdca15301741bca24e38c6906359a52df5b78892b35d143f",
    "t51_features.py": "2787be1a790ad6708b0a2b9f7959120fd201af330feaa093b36940fe273790d7",
    "t51_private_envelope.py": "fe5ad2809c8f85cf781571d20b06fb8caf0bc03bc970858e6d3ba3c65892ffdb",
}
BASE_SOURCE_SHA256 = "6a8a193ad7ad1cbc7ab976c0c7679f5892c7c779b3aad426ce0c27db61dc3f35"
SEEDS = (511203, 511204)
MODES = ("relation", "raw", "nuisance")
MODEL_NAMES = tuple(f"{seed}_{mode}" for seed in SEEDS for mode in MODES)
FIT_COUNT, CAL_COUNT, EPOCHS, BATCH, BUCKET_BATCHES = 4150, 144, 12, 32, 16
BATCHES_PER_EPOCH = math.ceil(FIT_COUNT / BATCH)
FIT_STEPS = EPOCHS * BATCHES_PER_EPOCH
PARAMETERS, VOCAB, INPUT_DIM = 216144, 1024, 873
MAX_JSON_BYTES = 16_000_000
MAX_HEADER_BYTES = 65_536
SELECTION_RULE = "minimum CAL token NLL; earliest exact tie; all epochs predeclared"
REQUIRED_JSON = (
    "protocol.json", "frozen.json", "checkpoint.json", "schedules.json",
    "selection.json", "export_status.json", "SHA256SUMS.json",
)
OPTIONAL_JSON = ("runtime.json",)
SCOPE = "T51 exported training contracts; no training, inference, caption access, or completion certification"


class _ContractViolation(AssertionError):
    pass


class _Checks:
    def __init__(self):
        self.counts = collections.Counter()

    def require(self, condition, category):
        if not condition:
            # Every category is authored below, never derived from file contents.
            raise _ContractViolation("T51 training contract failed: " + category)
        self.counts[category] += 1


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _finite_nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _hex(value, count):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{%d}" % count, value) is not None


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _ContractViolation("T51 training contract failed: duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(_value):
    raise _ContractViolation("T51 training contract failed: nonfinite JSON constant")


def _json_bytes(raw, label):
    try:
        return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except _ContractViolation:
        raise
    except Exception:
        raise _ContractViolation("T51 training contract failed: invalid JSON in " + label) from None


def _read_allowed(root, name, maximum, checks):
    path = root / name
    checks.require(not path.is_symlink() and path.is_file(), "allowed file is a regular file")
    checks.require(0 < path.stat().st_size <= maximum, "allowed file size bound")
    raw = path.read_bytes()
    checks.require(0 < len(raw) <= maximum, "allowed file read size bound")
    return raw


def expected_shapes():
    """Exact T50 Net with BPE1024: 21 F32 tensors, 216144 parameters."""
    d, embedding = 48, 32
    shapes = {
        "src.weight": [d, INPUT_DIM], "src.bias": [d],
        "emb.weight": [VOCAB, embedding],
        "initial.weight": [d, d], "initial.bias": [d],
        "decoder.weight_ih_l0": [3 * d, embedding],
        "decoder.weight_hh_l0": [3 * d, d],
        "decoder.bias_ih_l0": [3 * d], "decoder.bias_hh_l0": [3 * d],
        "query.weight": [d, d], "key.weight": [d, d],
        "out.weight": [VOCAB, 2 * d], "out.bias": [VOCAB],
    }
    for i in range(2):
        shapes.update({
            f"conv.{i}.weight": [d, d, 5], f"conv.{i}.bias": [d],
            f"norm.{i}.weight": [d], f"norm.{i}.bias": [d],
        })
    return shapes


def _audit_safetensors(raw, checks):
    checks.require(len(raw) >= 8, "safetensors prefix")
    header_size = struct.unpack("<Q", raw[:8])[0]
    checks.require(0 < header_size <= MAX_HEADER_BYTES and 8 + header_size < len(raw),
                   "safetensors header bound")
    header = _json_bytes(raw[8:8 + header_size], "safetensors header")
    checks.require(isinstance(header, dict), "safetensors header object")
    shapes = expected_shapes()
    checks.require(set(header) - {"__metadata__"} == set(shapes), "exact tensor names")
    if "__metadata__" in header:
        metadata = header["__metadata__"]
        checks.require(isinstance(metadata, dict) and
                       all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()),
                       "safetensors metadata layout")
    body_size = len(raw) - 8 - header_size
    intervals, parameters = [], 0
    for name, expected in shapes.items():
        item = header[name]
        checks.require(isinstance(item, dict) and set(item) == {"dtype", "shape", "data_offsets"},
                       "tensor metadata fields")
        shape, offsets = item["shape"], item["data_offsets"]
        checks.require(item["dtype"] == "F32", "tensor dtype F32")
        checks.require(isinstance(shape, list) and all(_integer(x, 1) for x in shape)
                       and shape == expected, "exact tensor shapes")
        checks.require(isinstance(offsets, list) and len(offsets) == 2
                       and all(_integer(x) for x in offsets), "tensor offset types")
        begin, end = offsets
        count = math.prod(expected)
        checks.require(0 <= begin <= end <= body_size and end - begin == count * 4,
                       "tensor offset sizes")
        values = np.frombuffer(raw, dtype="<f4", offset=8 + header_size + begin, count=count)
        checks.require(bool(np.isfinite(values).all()), "finite model weights")
        intervals.append((begin, end))
        parameters += count
    intervals.sort()
    checks.require(intervals[0][0] == 0 and intervals[-1][1] == body_size
                   and all(a[1] == b[0] for a, b in zip(intervals, intervals[1:])),
                   "safetensors contiguous complete layout")
    checks.require(parameters == PARAMETERS and body_size == PARAMETERS * 4,
                   "216144 parameters")
    return {"parameters": parameters, "tensors": len(shapes), "dtype": "F32",
            "finite": True, "sha256": _digest(raw), "bytes": len(raw)}


def _order_constraints(edges, maximum_sequence_length, total_sequence_lengths, checks):
    """Check stable-sort inequalities without recovering private target lengths.

    A recovered bucket order implies L[a] <= L[b] for adjacent entries. When
    their original RNG ranks are reversed, stable sorting requires L[a] < L[b].
    A strongly connected component containing a strict edge is impossible.
    Bounds after contraction are necessary checks, not an exact length solver.
    """
    adjacency, reverse = [[] for _ in range(FIT_COUNT)], [[] for _ in range(FIT_COUNT)]
    for a, b, _strict in edges:
        adjacency[a].append(b)
        reverse[b].append(a)
    seen, finish = [False] * FIT_COUNT, []
    for start in range(FIT_COUNT):
        if seen[start]:
            continue
        seen[start] = True
        stack = [(start, 0)]
        while stack:
            node, position = stack[-1]
            if position == len(adjacency[node]):
                finish.append(node)
                stack.pop()
                continue
            nxt = adjacency[node][position]
            stack[-1] = (node, position + 1)
            if not seen[nxt]:
                seen[nxt] = True
                stack.append((nxt, 0))
    component, sizes = [-1] * FIT_COUNT, []
    for start in reversed(finish):
        if component[start] != -1:
            continue
        index, count = len(sizes), 0
        component[start] = index
        stack = [start]
        while stack:
            node = stack.pop()
            count += 1
            for nxt in reverse[node]:
                if component[nxt] == -1:
                    component[nxt] = index
                    stack.append(nxt)
        sizes.append(count)
    checks.require(all(not strict or component[a] != component[b] for a, b, strict in edges),
                   "common stable length order has no strict cycle")
    dag, indegree = [{} for _ in sizes], [0] * len(sizes)
    for a, b, strict in edges:
        left, right = component[a], component[b]
        if left == right:
            continue
        if right not in dag[left]:
            indegree[right] += 1
        dag[left][right] = max(dag[left].get(right, 0), int(strict))
    queue = collections.deque(i for i, value in enumerate(indegree) if value == 0)
    lower, topology = [2] * len(sizes), []  # BOS + EOS, before private target content.
    while queue:
        node = queue.popleft()
        topology.append(node)
        for nxt, gap in dag[node].items():
            lower[nxt] = max(lower[nxt], lower[node] + gap)
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    checks.require(len(topology) == len(sizes), "length inequality DAG")
    upper = [maximum_sequence_length] * len(sizes)
    for node in reversed(topology):
        for nxt, gap in dag[node].items():
            upper[node] = min(upper[node], upper[nxt] - gap)
    checks.require(all(a <= b for a, b in zip(lower, upper)), "reported maximum length compatible")
    checks.require(sum(a * n for a, n in zip(lower, sizes)) <= total_sequence_lengths
                   <= sum(b * n for b, n in zip(upper, sizes)),
                   "reported total length necessary bounds")
    return {"stable_sort_inequalities": len(edges), "strict_inequalities": sum(x[2] for x in edges),
            "common_order_consistent": True, "aggregate_length_bounds_consistent": True,
            "exact_private_lengths_reconstructed": False}


def _audit_schedules(schedules, tokenizer, checks):
    checks.require(isinstance(schedules, dict) and set(schedules) == {str(s) for s in SEEDS},
                   "two exact schedule seeds")
    all_edges, reports = [], {}
    width = BATCH * BUCKET_BATCHES
    bucket_sizes = [min(width, FIT_COUNT - start) for start in range(0, FIT_COUNT, width)]
    slot_bucket = [bucket for bucket, size in enumerate(bucket_sizes)
                   for _ in range(math.ceil(size / BATCH))]
    slot_sizes = [min(BATCH, size - start) for size in bucket_sizes
                  for start in range(0, size, BATCH)]
    for seed in SEEDS:
        agenda = schedules[str(seed)]
        checks.require(isinstance(agenda, list) and len(agenda) == EPOCHS, "12 schedule epochs")
        rng = np.random.default_rng(seed)
        for batches in agenda:
            checks.require(isinstance(batches, list) and len(batches) == BATCHES_PER_EPOCH,
                           "130 batches per epoch")
            checks.require(all(isinstance(b, list) and 0 < len(b) <= BATCH for b in batches),
                           "batch size at most 32")
            flat = [i for batch in batches for i in batch]
            checks.require(all(_integer(i) and i < FIT_COUNT for i in flat), "FIT index integer bounds")
            checks.require(sorted(flat) == list(range(FIT_COUNT)), "each FIT index once per epoch")
            checks.require(sorted(map(len, batches)) == [22] + [32] * 129,
                           "one 22 and 129 full batches")
            permutation = rng.permutation(FIT_COUNT).tolist()
            # Shuffle an ordinary Python list just as bucket_schedule shuffles its list of groups.
            shuffled_slots = list(range(BATCHES_PER_EPOCH))
            rng.shuffle(shuffled_slots)
            unshuffled = [None] * BATCHES_PER_EPOCH
            bucket_sets = [set(permutation[start:start + width]) for start in range(0, FIT_COUNT, width)]
            for output_position, slot in enumerate(shuffled_slots):
                batch = batches[output_position]
                checks.require(len(batch) == slot_sizes[slot], "RNG group slot size")
                checks.require(set(batch) <= bucket_sets[slot_bucket[slot]], "RNG bucket assignment")
                unshuffled[slot] = batch
            cursor = 0
            for bucket, size in enumerate(bucket_sizes):
                count = math.ceil(size / BATCH)
                recovered = [i for batch in unshuffled[cursor:cursor + count] for i in batch]
                cursor += count
                original = permutation[bucket * width:bucket * width + size]
                checks.require(set(recovered) == set(original), "recovered bucket membership")
                ranks = {value: rank for rank, value in enumerate(original)}
                all_edges.extend((a, b, ranks[a] > ranks[b]) for a, b in zip(recovered, recovered[1:]))
        reports[str(seed)] = {"epochs": EPOCHS, "fit_indices_per_epoch": FIT_COUNT,
                              "batches_per_epoch": BATCHES_PER_EPOCH, "steps_per_model": FIT_STEPS,
                              "maximum_batch_size": BATCH, "rng_bucket_and_slot_sizes_verified": True}
    fit_roundtrip = tokenizer["fit_roundtrip"]
    order_report = _order_constraints(all_edges, fit_roundtrip["maximum_target_tokens"] + 1,
                                     fit_roundtrip["target_tokens_including_eos"] + FIT_COUNT, checks)
    return {"seeds": reports, "stable_order": order_report,
            "exact_agenda_regenerated_from_private_lengths": False,
            "interpretation": "RNG bucket assignments and shuffled slot sizes verified; recovered within-bucket orders satisfy common stable-sort constraints. Exact FIT target lengths were not read or reconstructed."}


def _roundtrip_contract(value, expected_clips, checks):
    checks.require(isinstance(value, dict), "tokenizer roundtrip record")
    for key in ("clips", "exact", "unk_tokens", "target_tokens_including_eos", "maximum_target_tokens"):
        checks.require(_integer(value.get(key)), "tokenizer roundtrip integer fields")
    checks.require(value["clips"] == value["exact"] == expected_clips and value["unk_tokens"] == 0,
                   "reported exact roundtrip population")
    total, maximum = value["target_tokens_including_eos"], value["maximum_target_tokens"]
    checks.require(maximum >= 1 and max(expected_clips, maximum) <= total <= maximum * expected_clips,
                   "roundtrip token aggregate bounds")


def _audit_training(extract_dir, expected_github_sha):
    checks = _Checks()
    checks.require(_hex(expected_github_sha, 40), "expected producer commit format")
    root = pathlib.Path(extract_dir).resolve()
    checks.require(root.is_dir(), "extracted directory")
    raw, docs = {}, {}
    for name in REQUIRED_JSON:
        raw[name] = _read_allowed(root, name, MAX_JSON_BYTES, checks)
        docs[name] = _json_bytes(raw[name], name)
        checks.require(isinstance(docs[name], dict), "training JSON object")
    manifest = docs["SHA256SUMS.json"]
    for name in OPTIONAL_JSON:
        if (root / name).exists() or (root / name).is_symlink():
            raw[name] = _read_allowed(root, name, MAX_JSON_BYTES, checks)
            docs[name] = _json_bytes(raw[name], name)
            checks.require(isinstance(docs[name], dict), "runtime JSON object")
    for name, content in raw.items():
        if name != "SHA256SUMS.json":
            checks.require(_hex(manifest.get(name), 64) and manifest[name] == _digest(content),
                           "training metadata manifest hash")
    export = docs["export_status.json"]
    checks.require(export.get("status") in ("complete", "partial_failure") and export.get("cache_exported") is False,
                   "declared encrypted export status")
    if export["status"] == "complete":
        checks.require("runtime.json" in docs, "complete export has runtime metadata")

    protocol, frozen = docs["protocol.json"], docs["frozen.json"]
    checkpoint, selection = docs["checkpoint.json"], docs["selection.json"]
    checks.require(protocol.get("stage") == "T51", "stage T51")
    checks.require(protocol.get("github_sha") == expected_github_sha, "producer commit identity")
    checks.require(protocol.get("implementation_sha256") == IMPLEMENTATION_SHA256,
                   "audited implementation hashes")
    checks.require(protocol.get("base_source_sha256") == BASE_SOURCE_SHA256, "exact T50 source hash")
    for key, expected in (("seeds", list(SEEDS)), ("modes", list(MODES)), ("epochs", EPOCHS),
                          ("batch", BATCH), ("fit_clips", FIT_COUNT), ("cal_clips", CAL_COUNT),
                          ("fit_recordings", 43), ("cal_recordings", 6),
                          ("parameters_per_model", PARAMETERS), ("input_dim", INPUT_DIM)):
        checks.require(protocol.get(key) == expected, "fixed training design")
    checks.require(protocol.get("optimizer") == "AdamW lr=.002 weight_decay=.004; grad clip1",
                   "optimizer declaration")
    checks.require(protocol.get("promotion") is False and protocol.get("cal_historical") is True
                   and protocol.get("dev_acquired") is False and protocol.get("test_acquired") is False,
                   "declared historical CAL scope")
    checks.require(frozen.get("protocol_sha256") == _digest(raw["protocol.json"]), "frozen protocol hash")
    checks.require(frozen.get("cal_used_for_nll_selection") is True
                   and frozen.get("cal_free_generation_opened") is False
                   and frozen.get("dev_opened") is False and frozen.get("test_opened") is False,
                   "freeze-stage declarations")
    checks.require(protocol.get("schedule_sha256") == _digest(raw["schedules.json"]), "protocol schedule hash")
    checks.require(protocol.get("selection_sha256") == _digest(raw["selection.json"]), "protocol selection hash")
    fit_ids, cal_ids = selection.get("fit_ids"), selection.get("cal_ids")
    checks.require(isinstance(fit_ids, list) and isinstance(cal_ids, list)
                   and all(isinstance(i, str) for i in fit_ids + cal_ids), "selection ID list types")
    checks.require(len(fit_ids) == len(set(fit_ids)) == FIT_COUNT and fit_ids == sorted(fit_ids),
                   "sorted unique FIT schedule index population")
    checks.require(len(cal_ids) == len(set(cal_ids)) == CAL_COUNT and not set(fit_ids) & set(cal_ids),
                   "distinct CAL population")
    tokenizer = protocol.get("tokenizer")
    checks.require(isinstance(tokenizer, dict) and tokenizer.get("vocab") == VOCAB
                   and tokenizer.get("type") == "BPE" and tokenizer.get("fit_only") is True
                   and type(tokenizer.get("character_coverage")) in (int, float)
                   and tokenizer["character_coverage"] == 1.0 and tokenizer.get("byte_fallback") is True
                   and tokenizer.get("normalization") == "identity after NFC/casefold/whitespace clean"
                   and _hex(tokenizer.get("sha256"), 64), "tokenizer configuration declaration")
    _roundtrip_contract(tokenizer.get("fit_roundtrip"), FIT_COUNT, checks)
    _roundtrip_contract(tokenizer.get("cal_roundtrip_no_refit"), CAL_COUNT, checks)
    checks.require(protocol.get("max_generation_tokens") == max(90, tokenizer["fit_roundtrip"]["maximum_target_tokens"]),
                   "FIT-derived direct generation cap")
    schedule_report = _audit_schedules(docs["schedules.json"], tokenizer, checks)

    models = frozen.get("models")
    checks.require(isinstance(models, dict) and set(models) == set(MODEL_NAMES)
                   and set(checkpoint) == set(MODEL_NAMES), "six exact model records")
    checks.require(checkpoint == models, "checkpoint and frozen records identical")
    checks.require({p.name for p in root.glob("*.safetensors")} == {name + ".safetensors" for name in MODEL_NAMES},
                   "six exact safetensors files")
    fit_tokens = tokenizer["fit_roundtrip"]["target_tokens_including_eos"]
    cal_tokens = tokenizer["cal_roundtrip_no_refit"]["target_tokens_including_eos"]
    model_report, initial_hashes = {}, {}
    for seed in SEEDS:
        initial = [models[f"{seed}_{mode}"].get("initial_state_sha256") for mode in MODES]
        checks.require(all(_hex(value, 64) for value in initial) and len(set(initial)) == 1,
                       "same recorded initial digest within seed")
        initial_hashes[str(seed)] = initial[0]
    checks.require(len(set(initial_hashes.values())) == len(SEEDS), "distinct recorded initial digests across seeds")
    for name in MODEL_NAMES:
        record = models[name]
        checks.require(isinstance(record, dict), "model record object")
        history = record.get("history")
        checks.require(isinstance(history, list) and len(history) == EPOCHS, "12 history epochs")
        losses = []
        for epoch, row in enumerate(history, 1):
            checks.require(isinstance(row, dict) and type(row.get("epoch")) is int and row["epoch"] == epoch,
                           "consecutive epoch history")
            checks.require(_finite_nonnegative(row.get("fit_online_token_nll"))
                           and _finite_nonnegative(row.get("cal_token_nll")), "finite nonnegative NLL history")
            checks.require(type(row.get("fit_tokens")) is int and row["fit_tokens"] == fit_tokens
                           and type(row.get("cal_target_tokens")) is int and row["cal_target_tokens"] == cal_tokens,
                           "all complete FIT CAL targets in every history epoch")
            losses.append(row["cal_token_nll"])
        best_index = min(range(EPOCHS), key=lambda i: losses[i])
        checks.require(type(record.get("selected_epoch")) is int and record["selected_epoch"] == best_index + 1,
                       "minimum CAL NLL earliest exact tie")
        checks.require(_finite_nonnegative(record.get("minimum_cal_nll"))
                       and record["minimum_cal_nll"] == losses[best_index], "selected CAL minimum equality")
        checks.require(type(record.get("parameters")) is int and record["parameters"] == PARAMETERS
                       and type(record.get("fit_steps")) is int and record["fit_steps"] == FIT_STEPS,
                       "recorded parameter and 1560 step counts")
        checks.require(record.get("reload_exact") is True and record.get("selection") == SELECTION_RULE
                       and _finite_nonnegative(record.get("train_seconds")), "selection and reload declarations")
        filename = name + ".safetensors"
        content = _read_allowed(root, filename, PARAMETERS * 4 + MAX_HEADER_BYTES + 8, checks)
        digest = _digest(content)
        checks.require(_hex(record.get("sha256"), 64) and digest == record["sha256"] == manifest.get(filename),
                       "weights frozen checkpoint manifest hashes")
        weight_report = _audit_safetensors(content, checks)
        model_report[name] = {**weight_report, "selected_epoch": best_index + 1,
                              "minimum_cal_nll": losses[best_index],
                              "minimum_tie_epochs": [i + 1 for i, value in enumerate(losses) if value == losses[best_index]],
                              "history_epochs": EPOCHS, "fit_steps": FIT_STEPS,
                              "producer_reported_reload_exact": True}
    if "runtime.json" in docs:
        runtime = docs["runtime.json"]
        checks.require(runtime.get("github_sha") == expected_github_sha
                       and runtime.get("implementation_sha256") == IMPLEMENTATION_SHA256,
                       "runtime producer identity")

    inspected = sorted(set(raw) | {name + ".safetensors" for name in MODEL_NAMES})
    return {"status": "PASS", "scope": SCOPE, "producer_github_sha": expected_github_sha,
            "producer_export_status": export["status"], "experiment_completion_certified": False,
            "inspected_filenames": inspected, "training_metadata_sha256": {name: _digest(value) for name, value in sorted(raw.items())},
            "models": model_report, "shared_tensor_shapes": expected_shapes(),
            "total_parameters": PARAMETERS * len(MODEL_NAMES), "schedules": schedule_report,
            "recorded_initial_sha256_by_seed": initial_hashes,
            "auditor_numpy_version": np.__version__, "checks": dict(sorted(checks.counts.items())),
            "limitations": [
                "No corpus, private captions, prediction file, source coordinates, or DEV/TEST receipts were read.",
                "Exact private FIT target lengths are not exported; RNG bucket membership, slot sizes and common stable-sort inequalities were checked, but exact length-based agenda regeneration is not certified.",
                "Initial-state hashes and reload_exact are producer declarations checked for consistency; initial tensors, Torch inference and optimizer updates were not regenerated.",
                "The selected epoch is the earliest exact minimum of the exported CAL NLL history. NLL was not recomputed, and intermediate checkpoint weights are not exported for independent epoch-to-weight attribution.",
                "A partial_failure export can pass these training-only checks if all six models were already frozen; this report never certifies experiment completion or final log transfer.",
            ]}


def audit_training(extract_dir, *, expected_github_sha=PRODUCER_COMMIT):
    """Return a JSON-serializable report, or raise a sanitized AssertionError."""
    try:
        return _audit_training(extract_dir, expected_github_sha)
    except _ContractViolation as exc:
        raise AssertionError(str(exc)) from None
    except Exception as exc:
        # Unexpected parser/library errors must not expose input values or paths.
        raise AssertionError("T51 training contract failed: invalid allowed evidence (" + type(exc).__name__ + ")") from None


def _fixture_write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _fixture_seal(root):
    protocol = json.loads((root / "protocol.json").read_text())
    protocol["schedule_sha256"] = _digest((root / "schedules.json").read_bytes())
    protocol["selection_sha256"] = _digest((root / "selection.json").read_bytes())
    _fixture_write_json(root / "protocol.json", protocol)
    frozen = json.loads((root / "frozen.json").read_text())
    frozen["protocol_sha256"] = _digest((root / "protocol.json").read_bytes())
    for name in MODEL_NAMES:
        frozen["models"][name]["sha256"] = _digest((root / (name + ".safetensors")).read_bytes())
    _fixture_write_json(root / "frozen.json", frozen)
    _fixture_write_json(root / "checkpoint.json", frozen["models"])
    _fixture_write_json(root / "SHA256SUMS.json", {p.name: _digest(p.read_bytes()) for p in root.iterdir()
                                                if p.is_file() and p.name != "SHA256SUMS.json"})


def _fixture(root):
    """Generate fake weights and numeric metadata only; no real text or sources."""
    lengths = [4 + (i * 7) % 47 for i in range(FIT_COUNT)]
    schedules = {}
    for seed in SEEDS:
        rng, agenda = np.random.default_rng(seed), []
        for _ in range(EPOCHS):
            order, batches = rng.permutation(FIT_COUNT).tolist(), []
            for start in range(0, FIT_COUNT, BATCH * BUCKET_BATCHES):
                bucket = sorted(order[start:start + BATCH * BUCKET_BATCHES], key=lambda i: lengths[i])
                batches.extend(bucket[j:j + BATCH] for j in range(0, len(bucket), BATCH))
            rng.shuffle(batches)
            agenda.append(batches)
        schedules[str(seed)] = agenda
    _fixture_write_json(root / "schedules.json", schedules)
    _fixture_write_json(root / "selection.json", {"fit_ids": [f"fit_{i:05d}" for i in range(FIT_COUNT)],
                                                 "cal_ids": [f"cal_{i:05d}" for i in range(CAL_COUNT)]})
    protocol = {"stage": "T51", "github_sha": PRODUCER_COMMIT, "implementation_sha256": IMPLEMENTATION_SHA256,
                "base_source_sha256": BASE_SOURCE_SHA256, "seeds": list(SEEDS), "modes": list(MODES),
                "epochs": EPOCHS, "batch": BATCH, "fit_clips": FIT_COUNT, "cal_clips": CAL_COUNT,
                "fit_recordings": 43, "cal_recordings": 6, "parameters_per_model": PARAMETERS, "input_dim": INPUT_DIM,
                "optimizer": "AdamW lr=.002 weight_decay=.004; grad clip1", "promotion": False,
                "cal_historical": True, "dev_acquired": False, "test_acquired": False, "max_generation_tokens": 90,
                "tokenizer": {"vocab": VOCAB, "type": "BPE", "fit_only": True, "character_coverage": 1.0,
                              "byte_fallback": True, "normalization": "identity after NFC/casefold/whitespace clean",
                              "sha256": _digest(b"synthetic tokenizer, no captions"),
                              "fit_roundtrip": {"clips": FIT_COUNT, "exact": FIT_COUNT, "unk_tokens": 0,
                                                "target_tokens_including_eos": sum(lengths) - FIT_COUNT,
                                                "maximum_target_tokens": max(lengths) - 1},
                              "cal_roundtrip_no_refit": {"clips": CAL_COUNT, "exact": CAL_COUNT, "unk_tokens": 0,
                                                         "target_tokens_including_eos": CAL_COUNT * 11,
                                                         "maximum_target_tokens": 11}}}
    _fixture_write_json(root / "protocol.json", protocol)
    models = {}
    for number, name in enumerate(MODEL_NAMES):
        header, parts, offset = {}, [], 0
        for key, shape in sorted(expected_shapes().items()):
            values = np.full(math.prod(shape), number / 100.0, dtype="<f4").tobytes()
            header[key] = {"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len(values)]}
            offset += len(values)
            parts.append(values)
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        (root / (name + ".safetensors")).write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(parts))
        losses = [1.8, 1.6, 1.4, 1.0, 1.2, 1.1, 1.0, 1.3, 1.25, 1.15, 1.1, 1.05]
        models[name] = {"selected_epoch": 4, "minimum_cal_nll": 1.0,
                        "history": [{"epoch": i + 1, "fit_online_token_nll": 2.0 - i / 20,
                                     "fit_tokens": sum(lengths) - FIT_COUNT, "cal_token_nll": value,
                                     "cal_target_tokens": CAL_COUNT * 11} for i, value in enumerate(losses)],
                        "parameters": PARAMETERS, "initial_state_sha256": _digest(("synthetic init " + name.split("_")[0]).encode()),
                        "fit_steps": FIT_STEPS, "train_seconds": 1.0, "reload_exact": True, "selection": SELECTION_RULE}
    _fixture_write_json(root / "frozen.json", {"models": models, "cal_used_for_nll_selection": True,
                                             "cal_free_generation_opened": False, "dev_opened": False, "test_opened": False})
    _fixture_write_json(root / "runtime.json", {"github_sha": PRODUCER_COMMIT, "implementation_sha256": IMPLEMENTATION_SHA256})
    _fixture_write_json(root / "export_status.json", {"status": "complete", "cache_exported": False})
    _fixture_seal(root)


def selftest():
    """Synthetic positive and tamper checks; no real artifact is opened."""
    completed = []
    with tempfile.TemporaryDirectory(prefix="t51_training_contract_synthetic_") as temp:
        root = pathlib.Path(temp)
        _fixture(root)
        originals = {p.name: p.read_bytes() for p in root.iterdir()}

        def restore():
            for name, content in originals.items():
                (root / name).write_bytes(content)

        def reject(label, mutate, seal=True):
            restore()
            mutate()
            if seal:
                _fixture_seal(root)
            try:
                audit_training(root)
            except AssertionError as exc:
                if "PRIVATE_SYNTHETIC_MARKER" in str(exc):
                    raise AssertionError("selftest failed: unsanitized error") from None
                completed.append(label)
            else:
                raise AssertionError("selftest failed: invalid synthetic evidence accepted")

        first = audit_training(root)
        assert first["status"] == "PASS" and len(first["models"]) == 6
        assert all(row["minimum_tie_epochs"] == [4, 7] for row in first["models"].values())
        completed.append("valid synthetic evidence and earliest exact tie")
        _fixture_write_json(root / "export_status.json", {"status": "partial_failure", "cache_exported": False})
        (root / "runtime.json").unlink()
        _fixture_seal(root)
        partial = audit_training(root)
        assert partial["producer_export_status"] == "partial_failure" and not partial["experiment_completion_certified"]
        completed.append("partial export can validate training without claiming completion")

        def wrong_commit():
            value = json.loads((root / "protocol.json").read_text())
            value["github_sha"] = "0" * 40
            _fixture_write_json(root / "protocol.json", value)
        reject("wrong producer commit rejected", wrong_commit)

        def nonfinite():
            path = root / (MODEL_NAMES[0] + ".safetensors")
            raw = bytearray(path.read_bytes())
            body = 8 + struct.unpack("<Q", raw[:8])[0]
            raw[body:body + 4] = struct.pack("<f", float("nan"))
            path.write_bytes(raw)
        reject("nonfinite weights rejected after hashes resealed", nonfinite)

        def wrong_shape():
            path = root / (MODEL_NAMES[0] + ".safetensors")
            raw = path.read_bytes()
            size = struct.unpack("<Q", raw[:8])[0]
            header = json.loads(raw[8:8 + size])
            header["src.weight"]["shape"] = [INPUT_DIM, 48]
            encoded = json.dumps(header, separators=(",", ":")).encode()
            encoded += b" " * (-len(encoded) % 8)
            path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw[8 + size:])
        reject("same-size wrong tensor shape rejected", wrong_shape)

        def late_tie():
            value = json.loads((root / "frozen.json").read_text())
            value["models"][MODEL_NAMES[0]]["selected_epoch"] = 7
            _fixture_write_json(root / "frozen.json", value)
        reject("late exact tie rejected", late_tie)

        def duplicate_index():
            value = json.loads((root / "schedules.json").read_text())
            value[str(SEEDS[0])][0][0][0] = value[str(SEEDS[0])][0][0][1]
            _fixture_write_json(root / "schedules.json", value)
        reject("duplicate schedule membership rejected", duplicate_index)

        def wrong_bucket():
            value = json.loads((root / "schedules.json").read_text())
            rng = np.random.default_rng(SEEDS[0])
            rng.permutation(FIT_COUNT)
            slots = list(range(BATCHES_PER_EPOCH))
            rng.shuffle(slots)
            left, right = slots.index(0), slots.index(BUCKET_BATCHES)
            groups = value[str(SEEDS[0])][0]
            groups[left][0], groups[right][0] = groups[right][0], groups[left][0]
            _fixture_write_json(root / "schedules.json", value)
        reject("RNG bucket mismatch rejected despite unique membership", wrong_bucket)

        def wrong_order():
            value = json.loads((root / "schedules.json").read_text())
            value[str(SEEDS[0])][0][0].reverse()
            _fixture_write_json(root / "schedules.json", value)
        reject("inconsistent stable sorting rejected", wrong_order)

        def malformed_json():
            (root / "protocol.json").write_bytes(b'{"private": "PRIVATE_SYNTHETIC_MARKER"')
        reject("malformed JSON error sanitized", malformed_json, seal=False)
    return {"status": "PASS", "scope": "synthetic selftest only; no real artifact, corpus, captions or private keys",
            "cases": completed, "case_count": len(completed), "auditor_numpy_version": np.__version__}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extract_dir", nargs="?", type=pathlib.Path)
    parser.add_argument("--expected-github-sha", default=PRODUCER_COMMIT,
                        help="Expected producer commit; explicit override for a rerun of the same audited implementation.")
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--selftest", action="store_true", help="Use generated synthetic evidence only.")
    args = parser.parse_args(argv)
    if args.selftest and args.extract_dir is not None:
        parser.error("--selftest does not accept an extract directory")
    if not args.selftest and args.extract_dir is None:
        parser.error("an extract directory or --selftest is required")
    try:
        report = selftest() if args.selftest else audit_training(args.extract_dir, expected_github_sha=args.expected_github_sha)
        text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            sys.stdout.write(text)
        return 0
    except AssertionError as exc:
        print(json.dumps({"status": "FAIL", "scope": SCOPE, "error": str(exc)}, allow_nan=False))
        return 1
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "scope": SCOPE, "error_class": type(exc).__name__}, allow_nan=False))
        return 1


if __name__ == "__main__":
    sys.exit(main())
