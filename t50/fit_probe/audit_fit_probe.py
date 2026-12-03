"""Independent T50 FIT-only evidence auditor.

Reads the decrypted private prediction file locally and emits aggregates/hashes
only. No Torch inference, source download, fitting, or new-bank evaluation.
"""
from __future__ import annotations
import argparse
import collections
import functools
import hashlib
import json
import math
import pathlib
import struct
import sys
import unicodedata

import numpy as np

SEEDS = (501203, 501204)
MODES = ("relation", "raw", "nuisance")
CONDITIONS = ("original", "zero", "static", "shuffle", "reverse", "mask_shuffle", "wrong_source", "blank")
EXPECTED_MODELS = {f"{seed}_{mode}" for seed in SEEDS for mode in MODES}
RUN_ID = 47029455146
PRODUCER_COMMIT = "48e6d957c16735b0b4983032262ff6f60957ab66"


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def clean(text):
    return " ".join(unicodedata.normalize("NFC", text.casefold()).split())


class Auditor:
    def __init__(self):
        self.counts = collections.Counter()

    def check(self, category, ok, context=""):
        if not ok:
            # Context is restricted to filenames, model/condition labels, public
            # IDs or numeric positions. Never pass prediction/reference text.
            raise AssertionError(f"{category} failed: {context}")
        self.counts[category] += 1


@functools.lru_cache(maxsize=20000)
def edit_text(hypothesis, reference, unit):
    a, b = (hypothesis.split(), reference.split()) if unit == "word" else (hypothesis, reference)
    # Keep the row short; Levenshtein distance is symmetric.
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j-1] + (x != y)))
        previous = current
    return previous[-1]


def safetensors_metadata(path, audit):
    raw = path.read_bytes()
    audit.check("safe_header", len(raw) >= 8, path.name)
    size = struct.unpack("<Q", raw[:8])[0]
    audit.check("safe_header", 0 < size < len(raw)-8, path.name)
    header = json.loads(raw[8:8+size])
    parameters = 0
    shapes = {}
    intervals = []
    for name, item in header.items():
        if name == "__metadata__":
            continue
        audit.check("weight_dtype", item["dtype"] == "F32", path.name + "/" + name)
        begin, end = item["data_offsets"]
        shape = item["shape"]
        audit.check("weight_offsets", 0 <= begin <= end <= len(raw)-8-size, path.name + "/" + name)
        audit.check("weight_size", end-begin == math.prod(shape)*4, path.name + "/" + name)
        array = np.frombuffer(raw, dtype="<f4", offset=8+size+begin, count=math.prod(shape))
        audit.check("finite_weights", bool(np.isfinite(array).all()), path.name + "/" + name)
        intervals.append((begin, end))
        shapes[name] = shape
        parameters += array.size
    intervals.sort()
    audit.check("weight_layout", bool(intervals) and intervals[0][0] == 0 and
                intervals[-1][1] == len(raw)-8-size and
                all(a[1] == b[0] for a, b in zip(intervals, intervals[1:])), path.name)
    return {"parameters": parameters, "tensors": len(shapes), "shapes": shapes}


def expected_shapes(vocab, fd=873, d=48, embedding=32):
    result = {
        "src.weight": [d, fd], "src.bias": [d],
        "emb.weight": [vocab, embedding],
        "initial.weight": [d, d], "initial.bias": [d],
        "decoder.weight_ih_l0": [3*d, embedding],
        "decoder.weight_hh_l0": [3*d, d],
        "decoder.bias_ih_l0": [3*d], "decoder.bias_hh_l0": [3*d],
        "query.weight": [d, d], "key.weight": [d, d],
        "out.weight": [vocab, 2*d], "out.bias": [vocab],
    }
    for i in range(2):
        result.update({
            f"conv.{i}.weight": [d, d, 5], f"conv.{i}.bias": [d],
            f"norm.{i}.weight": [d], f"norm.{i}.bias": [d],
        })
    return result


def aggregate(rows):
    n = len(rows)
    nw = sum(r["ref_words"] for r in rows)
    nc = sum(r["ref_characters"] for r in rows)
    ew = sum(r["word_edits"] for r in rows)
    ec = sum(r["character_edits"] for r in rows)
    return {
        "clips": n, "exact": sum(r["exact"] for r in rows),
        "word_edits": ew, "ref_words": nw, "wer": ew/nw,
        "character_edits": ec, "ref_characters": nc, "cer": ec/nc,
        "distinct_predictions": len({r["prediction_sha256"] for r in rows}),
        "eos": sum(r["eos"] for r in rows),
        "nonempty_predictions": sum(r["generated_words"] > 0 for r in rows),
        "empty_texts": sum(r["generated_words"] == 0 for r in rows),
        "generated_words": sum(r["generated_words"] for r in rows),
    }


def paired(a_rows, b_rows, episodes):
    """a minus b, exactly paired by clip, descriptive FIT arithmetic only."""
    a = {r["id"]: r for r in a_rows}
    b = {r["id"]: r for r in b_rows}
    ids = list(a)
    outcomes = collections.Counter((a[i]["exact"], b[i]["exact"]) for i in ids)
    aw, bw = sum(a[i]["word_edits"] for i in ids), sum(b[i]["word_edits"] for i in ids)
    ac, bc = sum(a[i]["character_edits"] for i in ids), sum(b[i]["character_edits"] for i in ids)
    nw = sum(a[i]["ref_words"] for i in ids)
    nc = sum(a[i]["ref_characters"] for i in ids)
    return {
        "clips": len(ids), "both_exact": outcomes[True, True],
        "a_only_exact": outcomes[True, False], "b_only_exact": outcomes[False, True],
        "neither_exact": outcomes[False, False],
        "prediction_hashes_differ": sum(a[i]["prediction_sha256"] != b[i]["prediction_sha256"] for i in ids),
        "word_error_difference_a_minus_b": aw-bw, "wer_difference_a_minus_b": (aw-bw)/nw,
        "character_error_difference_a_minus_b": ac-bc, "cer_difference_a_minus_b": (ac-bc)/nc,
        "ref_words": nw, "ref_characters": nc,
        "a_exact": sum(a[i]["exact"] for i in ids), "b_exact": sum(b[i]["exact"] for i in ids),
    }


def audit(extract_dir, parent_fit):
    check = Auditor()
    root = pathlib.Path(extract_dir).resolve()
    manifest = read(root/"SHA256SUMS.json")
    for name, expected_hash in manifest.items():
        path = (root/name).resolve()
        check.check("payload_path", path.is_relative_to(root) and pathlib.PurePosixPath(name).name == name, name)
        check.check("payload_hash", path.is_file() and sha(path) == expected_hash, name)
    actual = {p.name for p in root.iterdir() if p.is_file() and p.name != "SHA256SUMS.json"}
    check.check("payload_file_set", actual == set(manifest))
    check.check("no_eval_payload", not any(n.startswith(("cal_", "dev_", "test_")) for n in actual))

    protocol = read(root/"protocol.json")
    frozen = read(root/"frozen.json")
    results = read(root/"results.json")
    private = read(root/"private_predictions.json")
    controls = read(root/"controls.json")
    receipts = read(root/"fit64_acquisition.json")
    check.check("protocol_hash", sha(root/"protocol.json") == frozen["protocol_sha256"])
    check.check("fit_only", all(protocol[k] is False for k in ("cal_acquired", "dev_acquired", "test_acquired")))
    check.check("fit_only", all(frozen[k] is False for k in ("cal_opened", "dev_opened", "test_opened")))
    check.check("fixed_design", protocol["clips"] == 64 and protocol["epochs"] == 160 and protocol["batch"] == 16)
    check.check("fixed_design", tuple(protocol["seeds"]) == SEEDS and tuple(protocol["modes"]) == MODES)
    check.check("fixed_design", tuple(protocol["controls"]) == CONDITIONS)
    check.check("fixed_design", protocol["d"] == 48 and protocol["embedding"] == 32 and protocol["input_dim"] == 873)
    ids = protocol["ids"]
    episodes = protocol["episodes"]
    check.check("unique64", len(ids) == len(set(ids)) == 64 and set(episodes) == set(ids))
    check.check("recording_count", len(set(episodes.values())) == protocol["recordings"])

    parent_fit = pathlib.Path(parent_fit).resolve()
    check.check("parent_fit_hash", sha(parent_fit) == protocol["parent_fit_sha256"])
    parent = {r["id"]: r for r in read(parent_fit) if r["status"] == "admitted"}
    check.check("parent_fit_count", len(parent) == 1023)
    check.check("subset_just_fit", set(ids) <= set(parent))
    acquired = {r["id"]: r for r in receipts}
    check.check("acquisition64", len(receipts) == len(acquired) == 64 and set(acquired) == set(ids))
    for cid, rec in acquired.items():
        check.check("fit_split", rec["split"] == "train" and rec["status"] == "admitted", cid)
        check.check("frozen_source_identity", rec["sha256"] == rec["expected_sha256"] == parent[cid]["sha256"], cid)
        check.check("recording_identity", rec["episode"] == parent[cid]["episode"] == episodes[cid], cid)
        check.check("sampling_length", rec["frames"] >= 48, cid)

    check.check("six_models", set(frozen["models"]) == set(results) == set(private) == EXPECTED_MODELS)
    dimensions = {}
    selected_epochs = {}
    for seed in SEEDS:
        agenda = read(root/f"schedule_{seed}.json")
        check.check("160_epochs", len(agenda) == 160, str(seed))
        rng = np.random.default_rng(seed)
        for epoch, batches in enumerate(agenda):
            check.check("four_batches", len(batches) == 4 and all(len(b) == 16 for b in batches), str(seed))
            check.check("every_fit_index_once", sorted(sum(batches, [])) == list(range(64)), str(seed))
            generated = rng.permutation(64).tolist()
            check.check("deterministic_agenda", batches == [generated[k:k+16] for k in range(0, 64, 16)], str(seed))
        initial = {frozen["models"][f"{seed}_{m}"]["initial_state_sha256"] for m in MODES}
        check.check("matching_recorded_initial_hash", len(initial) == 1 and len(next(iter(initial))) == 64, str(seed))

    for name, record in frozen["models"].items():
        path = root/(name+".safetensors")
        check.check("frozen_weight_hash", sha(path) == record["sha256"], name)
        dims = safetensors_metadata(path, check)
        vocab = dims["shapes"]["emb.weight"][0]
        check.check("architecture", dims["shapes"] == expected_shapes(vocab), name)
        check.check("parameter_count", dims["parameters"] == record["parameters"] == protocol["parameters_per_arm"] == 216144, name)
        check.check("fixed_final_epoch", record["epochs"] == 160 and record["fit_steps"] == 640 and
                    record["selection"] == "fixed final epoch; no score-based checkpoint choice", name)
        check.check("reported_exact_reload", record["reload_exact"] is True, name)
        check.check("history_checkpoints", [h["epoch"] for h in record["history"]] == [1, 10, 40, 80, 120, 160], name)
        dimensions[name] = {"parameters": dims["parameters"], "tensors": dims["tensors"], "vocabulary": vocab,
                            "recorded_initial_sha256": record["initial_state_sha256"], "weight_sha256": record["sha256"]}
        selected_epochs[name] = 160

    refs = {cid: private[f"{SEEDS[0]}_relation"]["original"][cid]["reference"] for cid in ids}
    check.check("reference_normalization", all(clean(v) == v and len(v.split()) > 0 for v in refs.values()))
    donors = controls["donors"]
    check.check("donor_cohort", set(donors) == set(ids) and set(donors.values()) <= set(ids))
    check.check("different_donor", all(i != j for i, j in donors.items()))
    check.check("different_reference_donors", controls["different_reference_donors"] ==
                sum(refs[i] != refs[j] for i, j in donors.items()) == 64)
    check.check("same_recording_donor_count", controls["same_recording_donors"] ==
                sum(episodes[i] == episodes[j] for i, j in donors.items()))

    computed = {}
    metrics_rows = {}
    gate_reports = {}
    n_condition_reports = 0
    for name in sorted(EXPECTED_MODELS):
        check.check("conditions", set(results[name]) == set(private[name]) == set(CONDITIONS), name)
        computed[name], metrics_rows[name], gate_reports[name] = {}, {}, {}
        for condition in CONDITIONS:
            n_condition_reports += 1
            public = results[name][condition]
            detail = private[name][condition]
            check.check("prediction_ids", set(detail) == set(ids), name+"/"+condition)
            published_rows = {r["id"]: r for r in public["rows"]}
            check.check("receipt_ids", len(public["rows"]) == len(published_rows) == 64 and set(published_rows) == set(ids), name+"/"+condition)
            calculated = []
            for cid in ids:
                item = detail[cid]
                hyp, ref = item["prediction"], item["reference"]
                check.check("private_reference", ref == refs[cid], name+"/"+condition+"/"+cid)
                check.check("prediction_types", isinstance(hyp, str) and type(item["eos"]) is bool, name+"/"+condition+"/"+cid)
                tokens = item["token_ids"]
                vocab = dimensions[name]["vocabulary"]
                check.check("token_receipt", isinstance(tokens, list) and len(tokens) <= 40 and
                            all(type(t) is int and 3 <= t < vocab for t in tokens), name+"/"+condition+"/"+cid)
                check.check("generation_limit", item["eos"] or len(tokens) == 40, name+"/"+condition+"/"+cid)
                row = {"id": cid, "episode": episodes[cid], "prediction_sha256": text_sha(hyp),
                       "reference_sha256": text_sha(ref), "exact": hyp == ref,
                       "word_edits": edit_text(hyp, ref, "word"), "ref_words": len(ref.split()),
                       "character_edits": edit_text(hyp, ref, "character"), "ref_characters": len(ref),
                       "generated_words": len(hyp.split()), "eos": item["eos"]}
                for field, value in row.items():
                    check.check("private_to_public_receipt", published_rows[cid][field] == value,
                                name+"/"+condition+"/"+cid+"/"+field)
                calculated.append(row)
            current = aggregate(calculated)
            for field in ("clips", "exact", "word_edits", "ref_words", "character_edits", "ref_characters", "distinct_predictions", "eos"):
                check.check("aggregate_count", current[field] == public["summary"][field], name+"/"+condition+"/"+field)
            for field in ("wer", "cer"):
                check.check("aggregate_rate", abs(current[field]-public["summary"][field]) <= 1e-13, name+"/"+condition+"/"+field)
            check.check("raw_decoding_coverage", public["summary"]["coverage"] == 1. and public["summary"]["abstentions"] == 0,
                        name+"/"+condition)
            by_episode = {}
            for ep in sorted(set(episodes.values())):
                group = [r for r in calculated if r["episode"] == ep]
                ep_metrics = aggregate(group)
                by_episode[ep] = ep_metrics
                published = public["by_episode"][ep]
                for field in ("clips", "exact", "word_edits", "ref_words"):
                    check.check("recording_arithmetic", ep_metrics[field] == published[field], name+"/"+condition+"/"+ep+"/"+field)
            tokens = public["teacher_forced_tokens"]
            check.check("teacher_forced_ranking_order", 0 <= tokens["top1"] <= tokens["top3"] <= tokens["top5"] <= tokens["tokens"],
                        name+"/"+condition)
            check.check("teacher_forced_nll_finite", math.isfinite(tokens["nll"]) and tokens["nll"] >= 0, name+"/"+condition)
            if condition in ("blank", "zero"):
                gate = public["executed_integrity_gate"]
                check.check("gate_no_decoder", gate["clips"] == 64 and gate["emitted"] == 0 and
                            gate["abstentions"] == 64 and gate["decoder_inputs"] == 0, name+"/"+condition)
                gate_reports[name][condition] = gate
            current["by_recording"] = by_episode
            current["reported_not_independently_recomputed"] = {
                k: public["summary"][k] for k in ("chrfpp", "bleu4", "bleu_counts", "bleu_totals")}
            computed[name][condition] = current
            metrics_rows[name][condition] = calculated
        # These conditions produce identical nuisance input tensors by the
        # reviewed feature contract, despite differing source coordinates.
        if name.endswith("_nuisance"):
            original = private[name]["original"]
            for condition in ("zero", "static", "mask_shuffle", "wrong_source"):
                check.check("nuisance_control_invariance",
                            all(private[name][condition][cid] == original[cid] for cid in ids), name+"/"+condition)

    comparisons = {}
    for seed in SEEDS:
        relation = f"{seed}_relation"
        for other_mode in ("raw", "nuisance"):
            other = f"{seed}_{other_mode}"
            a = metrics_rows[relation]["original"]
            b = metrics_rows[other]["original"]
            key = relation+"_minus_"+other
            comparisons[key] = paired(a, b, episodes)
            comparisons[key]["by_recording"] = {
                ep: paired([r for r in a if r["episode"] == ep],
                           [r for r in b if r["episode"] == ep], episodes)
                for ep in sorted(set(episodes.values()))}
    controls_paired = {}
    descriptive = {}
    for name in sorted(EXPECTED_MODELS):
        a = metrics_rows[name]["original"]
        controls_paired[name] = {
            condition: paired(a, metrics_rows[name][condition], episodes)
            for condition in CONDITIONS if condition != "original"}
        original_exact = computed[name]["original"]["exact"]
        wrong_exact = computed[name]["wrong_source"]["exact"]
        descriptive[name] = {
            "original_exact": original_exact, "wrong_source_exact": wrong_exact,
            "exact_drop": original_exact-wrong_exact,
            "passes_predeclared_fit_only_diagnostic": original_exact >= 52 and original_exact-wrong_exact >= 32,
            "claim": "FIT memorization/source-sensitivity diagnostic only; no semantic generalization or promotion"}
    runtime = read(root/"runtime.json")
    public = {
        "status": "pass", "checks_passed": sum(check.counts.values()), "checks_by_category": dict(check.counts),
        "producer_run_id": RUN_ID, "producer_commit": PRODUCER_COMMIT,
        "input_manifest_sha256": sha(root/"SHA256SUMS.json"),
        "private_predictions_sha256": sha(root/"private_predictions.json"),
        "protocol_sha256": sha(root/"protocol.json"), "models": dimensions,
        "cohort": {"clips": 64, "recordings": len(set(episodes.values())),
                   "unique_reference_hashes": len(set(map(text_sha, refs.values()))),
                   "ids_sha256": text_sha("\n".join(ids)), "parent_fit_sha256": sha(parent_fit),
                   "acquired": "historical FIT only", "cal_dev_test_opened": False},
        "generation_reports_audited": n_condition_reports, "generation_rows_audited": n_condition_reports*64,
        "source_code_initialization": "The same recorded initial digest was checked within seed; initial states were not exported, so the digest cannot be independently regenerated without the exact Torch runtime.",
        "originals": {name: computed[name]["original"] for name in sorted(computed)},
        "all_conditions": computed, "relation_vs_comparators": comparisons,
        "controls_paired": controls_paired, "descriptive_fit_criterion": descriptive,
        "gate_reports": gate_reports, "runtime_reported_by_producer": runtime,
        "limits": [
            "No local Torch inference, model fitting, source/caption download or new evaluation bank.",
            "Word/character edit distances, WER, CER, literal exact matches, EOS receipts, diversity, hashes and paired counts independently recomputed from private text.",
            "EOS is audited as a saved generation receipt, not regenerated by running the decoder.",
            "SentencePiece decoding of saved token IDs was not rerun; local sentencepiece package is unavailable.",
            "BLEU and chrF++ are copied producer scores, not independently recomputed here.",
            "Teacher-forced token Top-1/3/5 are checked for internal bounds only, not recomputed from logits.",
            "Raw-network coverage=1 means decoding was attempted on every clip. Nonempty output counts and separate integrity gates are reported explicitly.",
            "The 64 examples are training examples. Paired differences are descriptive; no confidence interval or generalization claim.",
            "Source hashes/recordings and FIT membership were checked; the selection over all 1023 captions cannot be reconstructed without those private captions/tokenizer runtime.",
            "A report of zero decoder inputs is checked against the saved executed gate and the reviewed producer implementation, not against a new camera stream.",
        ],
    }
    # No literal hypotheses or references escape this function.
    return public


def self_test():
    assert edit_text("a b", "a c", "word") == 1
    assert edit_text("", "a b", "word") == 2
    assert edit_text("sí", "si", "character") == 1
    assert edit_text("a b", "ab", "character") == 1
    assert edit_text("x y z", "x", "word") == 2
    assert sum(math.prod(s) for s in expected_shapes(1024).values()) == 216144


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extract_dir", type=pathlib.Path, nargs="?")
    parser.add_argument("--parent-fit", type=pathlib.Path,
                        default=pathlib.Path(__file__).resolve().parents[1]/"cohort_audit/input/t42_frozen/fit_acquisition.json")
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test and args.extract_dir is None:
        print(json.dumps({"status": "self_test_pass", "torch_inference": False}))
        return
    if args.extract_dir is None:
        parser.error("extract_dir is required unless --self-test is used")
    result = audit(args.extract_dir, args.parent_fit)
    output = args.output or args.extract_dir.resolve().parent/"independent_fit_audit.json"
    if output.resolve().is_relative_to(args.extract_dir.resolve()):
        raise ValueError("Audit output must remain outside the immutable payload directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        "status": result["status"], "checks_passed": result["checks_passed"],
        "generation_reports_audited": result["generation_reports_audited"],
        "generation_rows_audited": result["generation_rows_audited"],
        "originals": {name: {k: v for k, v in metrics.items() if k not in ("by_recording", "reported_not_independently_recomputed")}
                      for name, metrics in result["originals"].items()},
        "descriptive_fit_criterion": result["descriptive_fit_criterion"],
        "output": str(output), "output_sha256": sha(output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

