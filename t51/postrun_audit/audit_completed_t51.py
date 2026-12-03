"""Independent, local, read-only audit of completed T51 evidence.

Predictions remain private inputs. Output contains aggregates, public recording
IDs and hashes; never reference/hypothesis strings. No Torch or corpus download.
"""
from __future__ import annotations
import argparse
import collections
import functools
import hashlib
import json
import math
from pathlib import Path
import sys
import unicodedata

PRODUCER_COMMIT = "e5b82fc3a8f65728b4c029cc2554be23a82adb0a"
RUN_ID = 47033788492
SEEDS = (511203, 511204)
MODES = ("relation", "raw", "nuisance")
CONDITIONS = ("original", "zero", "static", "shuffle", "mask_shuffle", "reverse", "wrong_source", "blank")
MODELS = tuple(f"{seed}_{mode}" for seed in SEEDS for mode in MODES)
BASELINES = ("t42_visual", "t42_language")
FIT_RECEIPT_SHA = "1590c744cc90a3b880e13035ca58b76df5a4771cc708396fb4792bf9d07c75bd"
CAL_RECEIPT_SHA = "e3c9972cb44bfd9302b6c45484a5b261a6842f185e2d1c7fd231e465d3fc3e24"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return digest(Path(path).read_bytes())


def text_sha(value):
    return digest(value.encode("utf-8"))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clean(value):
    return " ".join(unicodedata.normalize("NFC", value.casefold()).split())


class AuditError(AssertionError):
    pass


class Checks:
    def __init__(self):
        self.counts = collections.Counter()

    def check(self, category, condition, context=""):
        # Context must contain filenames, model labels, public IDs or numeric
        # positions only. Never pass a reference, hypothesis or tokenizer piece.
        if not condition:
            raise AuditError(category+": "+context)
        self.counts[category] += 1

    def close(self, category, a, b, context="", atol=1e-10):
        self.check(category, isinstance(a, (int, float)) and math.isfinite(a) and
                   math.isclose(a, b, rel_tol=1e-10, abs_tol=atol), context)


@functools.lru_cache(maxsize=50000)
def edit(hypothesis, reference, unit):
    a, b = (hypothesis.split(), reference.split()) if unit == "word" else (hypothesis, reference)
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(x != y)))
        previous = current
    return previous[-1]


def aggregate(rows):
    words, characters = sum(r["ref_words"] for r in rows), sum(r["ref_characters"] for r in rows)
    word_edits, char_edits = sum(r["word_edits"] for r in rows), sum(r["character_edits"] for r in rows)
    assert rows and words > 0 and characters > 0
    return {"clips": len(rows), "exact": sum(r["exact"] for r in rows),
            "word_edits": word_edits, "ref_words": words, "wer": word_edits/words,
            "character_edits": char_edits, "ref_characters": characters, "cer": char_edits/characters,
            "distinct_predictions": len({r["prediction_sha256"] for r in rows}),
            "eos": sum(r["eos"] for r in rows),
            "nonempty_predictions": sum(r["generated_words"] > 0 for r in rows),
            "empty_predictions": sum(r["generated_words"] == 0 for r in rows),
            "generated_words": sum(r["generated_words"] for r in rows)}


def paired(a_rows, b_rows):
    a, b = {r["id"]: r for r in a_rows}, {r["id"]: r for r in b_rows}
    assert len(a) == len(a_rows) == len(b_rows) == len(b) and set(a) == set(b)
    assert all(a[i]["reference_sha256"] == b[i]["reference_sha256"] for i in a)
    outcomes = collections.Counter((a[i]["exact"], b[i]["exact"]) for i in a)
    aw, bw = sum(v["word_edits"] for v in a.values()), sum(v["word_edits"] for v in b.values())
    ac, bc = sum(v["character_edits"] for v in a.values()), sum(v["character_edits"] for v in b.values())
    nw, nc = sum(v["ref_words"] for v in a.values()), sum(v["ref_characters"] for v in a.values())
    return {"clips": len(a), "both_exact": outcomes[True, True], "a_only_exact": outcomes[True, False],
            "b_only_exact": outcomes[False, True], "neither_exact": outcomes[False, False],
            "a_exact": sum(v["exact"] for v in a.values()), "b_exact": sum(v["exact"] for v in b.values()),
            "prediction_hashes_differ": sum(a[i]["prediction_sha256"] != b[i]["prediction_sha256"] for i in a),
            "word_error_difference_a_minus_b": aw-bw, "wer_difference_a_minus_b": (aw-bw)/nw,
            "character_error_difference_a_minus_b": ac-bc, "cer_difference_a_minus_b": (ac-bc)/nc,
            "ref_words": nw, "ref_characters": nc}


def paired_recordings(a, b):
    result = paired(a, b)
    episodes = sorted({r["episode"] for r in a})
    result["by_recording"] = {ep: paired([r for r in a if r["episode"] == ep],
                                        [r for r in b if r["episode"] == ep]) for ep in episodes}
    result["scope"] = "descriptive historical CAL, selected using CAL NLL; no blind-test confidence interval"
    return result


def verify_manifest(root, check):
    manifest = read(root/"SHA256SUMS.json")
    check.check("manifest_type", isinstance(manifest, dict) and bool(manifest))
    for name, expected in manifest.items():
        path = root/name
        check.check("manifest_path", Path(name).name == name and not path.is_symlink() and
                    path.resolve().is_relative_to(root.resolve()) and path.is_file(), name)
        check.check("manifest_digest", isinstance(expected, str) and len(expected) == 64 and file_sha(path) == expected, name)
    actual = {p.name for p in root.iterdir() if p.name != "SHA256SUMS.json"}
    check.check("manifest_payload_set", actual == set(manifest))
    check.check("forbidden_payload", not any(n.lower().startswith(("dev_", "test_")) for n in manifest))
    status = read(root/"export_status.json")
    check.check("completed_export", status["status"] == "complete" and status["cache_exported"] is False)
    check.check("no_failure_payload", "failure.json" not in manifest)
    return manifest


def verify_cohorts(root, parent_inputs, protocol, selection, check):
    parent_files = {"fit": parent_inputs/"t41/fit_acquisition.json", "cal": parent_inputs/"t42_frozen/cal_acquisition.json"}
    parent_hashes = {"fit": FIT_RECEIPT_SHA, "cal": CAL_RECEIPT_SHA}
    cohorts, receipts = {}, {}
    for stage, n in (("fit", 4150), ("cal", 144)):
        check.check("parent_receipt_hash", file_sha(parent_files[stage]) == parent_hashes[stage], stage)
        parent_rows = read(parent_files[stage])
        parent = {r["id"]: r for r in parent_rows}
        ids = selection[stage+"_ids"]
        check.check("selected_cohort", len(ids) == len(set(ids)) == len(parent) == len(parent_rows) == n and set(ids) == set(parent), stage)
        check.check("selected_parent", selection[stage+"_parent_sha256"] == parent_hashes[stage], stage)
        rows = read(root/(stage+"_acquisition.json"))
        current = {r["id"]: r for r in rows}
        check.check("acquired_cohort", len(rows) == len(current) == n and set(current) == set(ids), stage)
        changed_caches = []
        for cid, row in current.items():
            reference = parent[cid]
            check.check("receipt_status", row["status"] == "admitted" and row["split"] == "train", stage+"/"+cid)
            check.check("receipt_source_hash", row["sha256"] == row["expected_sha256"] == reference["sha256"] == reference["expected_sha256"], stage+"/"+cid)
            for field in ("episode", "frames", "fps"):
                check.check("receipt_parent_contract", row[field] == reference[field], stage+"/"+cid+"/"+field)
            cache_hash = row["cache_sha256"]
            check.check("derived_cache_hash_format", isinstance(cache_hash, str) and len(cache_hash) == 64 and
                        all(c in "0123456789abcdef" for c in cache_hash), stage+"/"+cid)
            if cache_hash != reference["cache_sha256"]:
                changed_caches.append({"clip_id_sha256": text_sha(cid), "parent_cache_sha256": reference["cache_sha256"],
                                       "new_cache_sha256": cache_hash})
        records = {r["episode"] for r in current.values()}
        check.check("recording_count", len(records) == protocol[stage+"_recordings"] == {"fit": 43, "cal": 6}[stage], stage)
        cohorts[stage] = {"clips": n, "recordings": len(records), "parent_receipt_sha256": parent_hashes[stage],
                          "new_receipt_sha256": file_sha(root/(stage+"_acquisition.json")),
                          "derived_cache_hashes_equal_parent": n-len(changed_caches),
                          "changed_derived_cache_hashes": changed_caches,
                          "derived_cache_identity_scope": "raw source hash is required identical; regenerated NPZ bytes may vary and mismatches are reported, never treated as verified tensor identity"}
        receipts[stage] = current
    check.check("recording_split", not ({r["episode"] for r in receipts["fit"].values()} & {r["episode"] for r in receipts["cal"].values()}))
    check.check("id_split", not (set(receipts["fit"]) & set(receipts["cal"])))
    sampling = read(root/"sampling.json")
    for stage in ("fit", "cal"):
        check.check("sampling_cohort", set(sampling[stage]) == set(receipts[stage]), stage)
        duplicates = 0
        for cid, row in sampling[stage].items():
            n = receipts[stage][cid]["frames"]
            check.check("sampling_receipt", row["native_frames"] == n and row["sampled_frames"] == 48 and
                        row["unique_native_frames"] == min(48, n) and row["duplicated_intervals"] == max(0, 48-n), stage+"/"+cid)
            duplicates += row["duplicated_intervals"]
        cohorts[stage]["duplicated_sampling_intervals"] = duplicates
        cohorts[stage]["clips_under48_native_frames"] = sum(r["frames"] < 48 for r in receipts[stage].values())
    return cohorts, receipts


def token_arithmetic(tokens, expected_count, minimum_nll, check, label):
    total = tokens["tokens_including_eos"]
    check.check("token_denominator", total == expected_count and total > 0, label)
    check.check("token_ranking", 0 <= tokens["top1"] <= tokens["top3"] <= tokens["top5"] <= total, label)
    for rank in (1, 3, 5):
        check.close("token_topk_rate", tokens[f"top{rank}_rate"], tokens[f"top{rank}"]/total, label+"/"+str(rank))
    check.close("selected_nll_reloaded", tokens["nll"], minimum_nll, label, atol=1e-8)
    per = tokens["by_token_id"]
    actual = predicted = tp = 0
    f1 = []
    for k, row in per.items():
        check.check("token_id", k.isdecimal() and 0 <= int(k) < 1024, label)
        support, guessed, correct = row["support"], row["predicted"], row["tp"]
        check.check("token_counts", all(type(v) is int and v >= 0 for v in (support, guessed, correct)) and
                    correct <= min(support, guessed) and support+guessed > 0, label+"/"+k)
        value = 2*correct/(support+guessed)
        check.close("token_f1_arithmetic", row["f1"], value, label+"/"+k)
        f1.append(value); actual += support; predicted += guessed; tp += correct
    check.check("token_count_sums", actual == predicted == total and tp == tokens["top1"], label)
    check.close("token_macro_f1_arithmetic", tokens["macro_f1_active_tokens"], sum(f1)/len(f1), label)
    return {"tokens_including_eos": total, "top1": tokens["top1"], "top3": tokens["top3"], "top5": tokens["top5"],
            "top1_rate": tokens["top1"]/total, "top3_rate": tokens["top3"]/total, "top5_rate": tokens["top5"]/total,
            "macro_f1_active_tokens": sum(f1)/len(f1), "nll": tokens["nll"],
            "scope": "teacher-forced token receipts/arithmetic checked; logits not independently recomputed"}


def audit(root, parent_inputs, expected_commit=PRODUCER_COMMIT, parent_tokenizer_zip=None, expected_run_id=RUN_ID):
    from audit_training_contract import audit_training
    from lexical_diagnostics import audit_lexical_originals
    from audit_saved_token_decodes import audit_saved_decodes
    root, parent_inputs = Path(root).resolve(), Path(parent_inputs).resolve()
    check = Checks()
    manifest = verify_manifest(root, check)
    protocol, selection = read(root/"protocol.json"), read(root/"selection.json")
    training = audit_training(root, expected_github_sha=expected_commit)
    check.check("producer_commit", protocol["github_sha"] == expected_commit)
    check.check("no_new_evaluation_bank", protocol["dev_acquired"] is False and protocol["test_acquired"] is False and
                protocol["cal_historical"] is True and protocol["promotion"] is False)
    check.check("tokenizer_fit_only", protocol["tokenizer"]["fit_only"] is True and
                protocol["tokenizer"]["character_coverage"] == 1 and protocol["tokenizer"]["byte_fallback"] is True)
    check.check("tokenizer_hash", file_sha(root/"text.model") == protocol["tokenizer"]["sha256"])
    check.check("roundtrip_receipts", protocol["tokenizer"]["fit_roundtrip"]["clips"] ==
                protocol["tokenizer"]["fit_roundtrip"]["exact"] == 4150 and
                protocol["tokenizer"]["cal_roundtrip_no_refit"]["clips"] ==
                protocol["tokenizer"]["cal_roundtrip_no_refit"]["exact"] == 144 and
                protocol["tokenizer"]["fit_roundtrip"]["unk_tokens"] ==
                protocol["tokenizer"]["cal_roundtrip_no_refit"]["unk_tokens"] == 0)
    check.check("generation_caps", protocol["T42_generation_limit"] == 90 and protocol["max_generation_tokens"] ==
                max(90, protocol["tokenizer"]["fit_roundtrip"]["maximum_target_tokens"]))
    cohorts, receipts = verify_cohorts(root, parent_inputs, protocol, selection, check)
    ids = selection["cal_ids"]
    episodes = {cid: receipts["cal"][cid]["episode"] for cid in ids}
    results, private = read(root/"results.json"), read(root/"private_predictions.json")
    checkpoint = read(root/"checkpoint.json")
    check.check("model_sets", set(results["models"]) == set(MODELS) and set(results["baselines"]) == set(BASELINES) and
                set(private) == set(MODELS+BASELINES))
    refs = {cid: private[MODELS[0]]["original"][cid]["reference"] for cid in ids}
    check.check("reference_normalization", all(isinstance(v, str) and clean(v) == v and len(v.split()) > 0 for v in refs.values()))
    controls = read(root/"controls.json")
    donors = controls["donors"]
    check.check("donor_cohort", set(donors) == set(ids) and set(donors.values()) <= set(ids))
    check.check("different_reference_donors", controls["all_different_reference"] is True and
                all(i != j and refs[i] != refs[j] for i, j in donors.items()))
    check.check("donor_recordings", controls["same_recording"] == sum(episodes[i] == episodes[j] for i, j in donors.items()))
    metrics, rows_by_model, token_reports, gates = {}, {}, {}, {}
    audited_rows = reports = 0
    for name in MODELS+BASELINES:
        conditions = CONDITIONS if name in MODELS else ("original",)
        current_results = results["models"][name] if name in MODELS else {"original": results["baselines"][name]}
        check.check("condition_set", set(current_results) == set(private[name]) == set(conditions), name)
        metrics[name], rows_by_model[name], gates[name] = {}, {}, {}
        limit = protocol["max_generation_tokens"] if name in MODELS else 90
        for condition in conditions:
            reports += 1
            public, detail = current_results[condition], private[name][condition]
            check.check("private_cohort", set(detail) == set(ids), name+"/"+condition)
            published_rows = {r["id"]: r for r in public["rows"]}
            check.check("public_cohort", len(public["rows"]) == len(published_rows) == 144 and set(published_rows) == set(ids), name+"/"+condition)
            rows = []
            for cid in ids:
                item = detail[cid]
                hyp, ref = item["prediction"], item["reference"]
                check.check("reference_identity", ref == refs[cid], name+"/"+condition+"/"+cid)
                check.check("prediction_type", isinstance(hyp, str) and type(item["eos"]) is bool, name+"/"+condition+"/"+cid)
                tokens = item["token_ids"]
                check.check("token_receipt", isinstance(tokens, list) and 0 <= len(tokens)+int(item["eos"]) <= limit and
                            all(type(t) is int and 3 <= t < 1024 for t in tokens) and
                            (item["eos"] or len(tokens) == limit), name+"/"+condition+"/"+cid)
                row = {"id": cid, "episode": episodes[cid], "prediction_sha256": text_sha(hyp), "reference_sha256": text_sha(ref),
                       "exact": hyp == ref, "word_edits": edit(hyp, ref, "word"), "ref_words": len(ref.split()),
                       "character_edits": edit(hyp, ref, "character"), "ref_characters": len(ref),
                       "generated_words": len(hyp.split()), "eos": item["eos"]}
                for key, value in row.items():
                    check.check("private_to_public", published_rows[cid][key] == value, name+"/"+condition+"/"+cid+"/"+key)
                rows.append(row); audited_rows += 1
            summary, reported = aggregate(rows), public["summary"]
            for key in ("clips", "exact", "word_edits", "ref_words", "character_edits", "ref_characters", "distinct_predictions", "eos"):
                check.check("metric_count", reported[key] == summary[key], name+"/"+condition+"/"+key)
            for key in ("wer", "cer"):
                check.close("metric_rate", reported[key], summary[key], name+"/"+condition+"/"+key)
            check.check("raw_decode_coverage", reported["coverage"] == 1 and reported["abstentions"] == 0, name+"/"+condition)
            check.close("raw_exact_precision", reported["exact_precision_conditional"], summary["exact"]/144, name+"/"+condition)
            by_ep = {}
            check.check("recording_set", set(public["by_episode"]) == set(episodes.values()), name+"/"+condition)
            for ep in sorted(set(episodes.values())):
                part = aggregate([r for r in rows if r["episode"] == ep]); by_ep[ep] = part
                for key in ("clips", "exact", "word_edits", "ref_words"):
                    check.check("recording_metric", public["by_episode"][ep][key] == part[key], name+"/"+condition+"/"+ep+"/"+key)
            macro = sum(v["wer"] for v in by_ep.values())/len(by_ep)
            check.close("macro_recording_wer", reported["macro_recording_wer"], macro, name+"/"+condition)
            summary["macro_recording_wer"] = macro
            summary["by_recording"] = by_ep
            for key in ("bleu4", "chrfpp"):
                check.check("reported_text_metric_range", math.isfinite(reported[key]) and 0 <= reported[key] <= 100.0000001, name+"/"+condition+"/"+key)
            check.check("bleu_counts", len(reported["bleu_counts"]) == len(reported["bleu_totals"]) == 4 and
                        all(0 <= a <= b for a, b in zip(reported["bleu_counts"], reported["bleu_totals"])), name+"/"+condition)
            summary["producer_metrics_not_recomputed"] = {k: reported[k] for k in ("chrfpp", "bleu4", "bleu_counts", "bleu_totals")}
            elapsed = public["generation_seconds"]
            check.check("generation_time", isinstance(elapsed, (int, float)) and math.isfinite(elapsed) and elapsed > 0, name+"/"+condition)
            if name in MODELS:
                check.close("generation_latency_arithmetic", public["generation_ms_per_clip_batch32"], elapsed*1000/144, name+"/"+condition)
            summary["generation_seconds_reported"] = elapsed
            summary["amortized_ms_per_clip_reported"] = elapsed*1000/144
            summary["batch"] = 32 if name in MODELS else 12
            if "teacher_forced_tokens" in public:
                check.check("teacher_tokens_scope", name in MODELS and condition == "original", name+"/"+condition)
                token_reports[name] = token_arithmetic(public["teacher_forced_tokens"], protocol["tokenizer"]["cal_roundtrip_no_refit"]["target_tokens_including_eos"],
                                                       checkpoint[name]["minimum_cal_nll"], check, name)
            if name in MODELS and condition in ("original", "zero", "blank"):
                gate = public["executed_integrity_gate"]
                emitted, abstained = gate["emitted"], gate["abstentions"]
                correct = gate["correct_emitted"]
                check.check("gate_counts", gate["clips"] == 144 and type(emitted) is int and type(abstained) is int and
                            0 <= emitted <= 144 and emitted+abstained == 144 and gate["decoder_inputs"] == emitted and 0 <= correct <= emitted, name+"/"+condition)
                check.close("gate_coverage", gate["coverage"], emitted/144, name+"/"+condition)
                if emitted:
                    check.close("gate_conditional_precision", gate["exact_precision_conditional"], correct/emitted, name+"/"+condition)
                else:
                    check.check("gate_zero_precision", gate["exact_precision_conditional"] is None and correct == 0, name+"/"+condition)
                if condition in ("zero", "blank"):
                    check.check("no_geometry_gate", emitted == correct == gate["decoder_inputs"] == 0 and abstained == 144, name+"/"+condition)
                if emitted == 144:
                    check.check("all_admitted_correct_count", correct == summary["exact"], name+"/"+condition)
                gates[name][condition] = {**gate, "verification": "aggregate receipt and arithmetic; accepted clip IDs and gate outputs are not exported"}
            metrics[name][condition], rows_by_model[name][condition] = summary, rows
        if name.endswith("_nuisance"):
            for condition in ("zero", "static", "mask_shuffle", "wrong_source"):
                check.check("nuisance_invariance", private[name][condition] == private[name]["original"], name+"/"+condition)
    check.check("teacher_token_reports", set(token_reports) == set(MODELS))
    check.check("report_denominators", reports == 50 and audited_rows == 7200)
    interventions = results["interventions"]
    check.check("intervention_set", set(interventions) == set(CONDITIONS))
    for condition, item in interventions.items():
        check.check("intervention_bounds", item["frames"] == 144*48 and 0 <= item["coordinate_frames_changed"] <= 144*48 and
                    item["clock_identical"] is True and type(item["mask_identical"]) is bool, condition)
        if condition in ("original", "zero", "static", "mask_shuffle", "wrong_source"):
            check.check("intervention_mask_contract", item["mask_identical"] is True, condition)
    comparisons = {}
    for seed in SEEDS:
        a = f"{seed}_relation"
        for b in (f"{seed}_raw", f"{seed}_nuisance"):
            comparisons[a+"_minus_"+b] = paired_recordings(rows_by_model[a]["original"], rows_by_model[b]["original"])
    for a in MODELS:
        for b in BASELINES:
            comparisons[a+"_minus_"+b] = paired_recordings(rows_by_model[a]["original"], rows_by_model[b]["original"])
    controls_paired = {name: {condition: paired_recordings(rows_by_model[name]["original"], rows_by_model[name][condition])
                              for condition in CONDITIONS if condition != "original"} for name in MODELS}
    lexical = audit_lexical_originals(private, ids, episodes)
    if parent_tokenizer_zip is None:
        parent_tokenizer_zip = Path(__file__).resolve().parents[2]/"recovered/t42/t42-reference-audit.zip"
    token_decodes = audit_saved_decodes(root, private, parent_tokenizer_zip, protocol)
    runtime = read(root/"runtime.json")
    check.check("runtime_commit", runtime["github_sha"] == expected_commit)
    check.check("runtime_no_camera_or_certification", runtime["camera_measured"] is False and runtime["BERTScore_computed"] is False and runtime["certified_factual_audit"] is False)
    for key in ("wall_seconds", "rss_max_kib_linux", "user_cpu_seconds", "system_cpu_seconds"):
        check.check("runtime_resources", isinstance(runtime[key], (int, float)) and math.isfinite(runtime[key]) and runtime[key] >= 0, key)
    return {
        "status": "PASS", "scope": "completed historical CAL evidence audit; no promotion, new test or new inference",
        "producer_commit": expected_commit, "producer_run_id_expected": expected_run_id,
        "run_id_provenance": "caller-provided expectation; the payload records commit identity but not workflow run ID",
        "workflow_success_independently_checked_by_this_script": False,
        "payload_manifest_sha256": file_sha(root/"SHA256SUMS.json"), "payload_files": len(manifest),
        "private_predictions_sha256": file_sha(root/"private_predictions.json"),
        "checks_passed": sum(check.counts.values()), "checks_by_category": dict(sorted(check.counts.items())),
        "training_contract_audit": training, "cohorts": cohorts,
        "generation_reports_audited": reports, "generation_rows_audited": audited_rows,
        "reference_words": sum(len(v.split()) for v in refs.values()), "reference_characters": sum(len(v) for v in refs.values()),
        "originals": {name: v["original"] for name, v in metrics.items()}, "all_conditions": metrics,
        "paired_original_comparisons": comparisons, "controls_paired": controls_paired,
        "teacher_forced_token_arithmetic": token_reports, "saved_token_decodes": token_decodes, "gate_reports": gates,
        "intervention_receipts_not_geometry_recomputed": interventions,
        "lexical_diagnostics_original_only": lexical, "runtime_reported_by_producer": runtime,
        "limits": ["CAL144 is historical and was used to select checkpoints; not an independent blind test.",
                   "No signer identities are certified by recording separation.",
                   "No local Torch inference, fitting, source extraction or new-bank acquisition.",
                   "Regenerated cache hashes are compared but NPZ arrays are not exported; raw source identity alone does not certify derived tensor byte identity.",
                   "chrF++ and BLEU are producer measurements, not recomputed here.",
                   "EOS and generation receipts are checked; network generation was not rerun.",
                   "Tokenizer roundtrip receipts are not independently re-encoded without SentencePiece.",
                   "Teacher-forced token ranks/F1 are not sign or translation Top-k; only their arithmetic is checked.",
                   "Gate acceptance clip IDs/outputs are absent; partial-coverage conditional correctness is a producer receipt.",
                   "Lexical marker differences are not certified factual, negation-scope, referent or hallucination errors.",
                   "Timing is offline/batched and excludes real camera capture; runtime wall is recorded before export.",
                   "V6.2/RGB isolated recognition metrics are not comparable to these translation denominators."]}


def self_test():
    assert edit("a b", "a c", "word") == 1
    assert edit("", "a b", "word") == 2
    assert edit("sí", "si", "character") == 1
    rows = []
    for i, (hyp, ref) in enumerate((("a", "a b"), ("x c", "c"))):
        rows.append({"id": str(i), "episode": "fixture", "reference_sha256": text_sha(ref),
                     "prediction_sha256": text_sha(hyp), "exact": hyp == ref,
                     "word_edits": edit(hyp, ref, "word"), "ref_words": len(ref.split()),
                     "character_edits": edit(hyp, ref, "character"), "ref_characters": len(ref),
                     "generated_words": len(hyp.split()), "eos": True})
    assert aggregate(rows)["wer"] == 2/3
    p = paired(rows, list(reversed(rows)))
    assert p["word_error_difference_a_minus_b"] == 0 and p["prediction_hashes_differ"] == 0
    from lexical_diagnostics import self_test as lexical_self_test
    from audit_saved_token_decodes import self_test as decode_self_test
    lexical_self_test()
    decode_self_test()


def main():
    workspace = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path, nargs="?")
    parser.add_argument("--parent-inputs", type=Path, default=workspace/"t50/cohort_audit/input")
    parser.add_argument("--expected-commit", default=PRODUCER_COMMIT)
    parser.add_argument("--expected-run-id", type=int, default=None)
    parser.add_argument("--parent-tokenizer-zip", type=Path, default=workspace/"recovered/t42/t42-reference-audit.zip")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test and args.artifact is None:
        print(json.dumps({"status": "self_test_pass", "real_artifact_read": False, "training_or_inference": False}))
        return 0
    if args.artifact is None:
        parser.error("artifact is required unless --self-test is used")
    if args.expected_commit != PRODUCER_COMMIT and args.expected_run_id is None:
        parser.error("a different commit requires an explicit --expected-run-id")
    expected_run_id = args.expected_run_id if args.expected_run_id is not None else RUN_ID
    if expected_run_id <= 0:
        parser.error("--expected-run-id must be positive")
    output = args.output or Path(__file__).with_name("completed_t51_audit.json")
    if output.resolve().is_relative_to(args.artifact.resolve()):
        parser.error("output must remain outside the immutable payload")
    try:
        result = audit(args.artifact, args.parent_inputs, args.expected_commit, args.parent_tokenizer_zip, expected_run_id)
    except Exception as exc:
        failure = {"status": "FAIL", "exception_class": type(exc).__name__, "exception_repr_sha256": text_sha(repr(exc))}
        if isinstance(exc, AuditError):
            failure["safe_check_context"] = str(exc)
        print(json.dumps(failure))
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()
    output.write_bytes(payload)
    print(json.dumps({"status": result["status"], "checks_passed": result["checks_passed"],
                      "reports": result["generation_reports_audited"], "rows": result["generation_rows_audited"],
                      "output": str(output), "sha256": digest(payload),
                      "originals": {name: {key: v[key] for key in ("clips", "exact", "word_edits", "ref_words", "wer", "character_edits", "ref_characters", "cer", "distinct_predictions", "eos")}
                                    for name, v in result["originals"].items()}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
