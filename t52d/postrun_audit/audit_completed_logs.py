"""Reconstruct T52D JSON files from immutable completed job logs and audit metadata.

No network, corpus arrays, captions, training or inference. Source-array checks
are runner-reported and content-hashed; they cannot be repeated without sources.
"""
import argparse
import collections
import hashlib
import json
import math
import pathlib
import re
import statistics

RUN = 47043853126
JOB = 144038613933
COMMIT = "ac2b5bd6bcd74d4e75cb393306bd99bd978fb938"
TREE = "5414508d1a02b2647505f71b3577a6bf9e41903e"
PLAN_SHA = "f760e3e1847326c1a1e0bbbd6ba1b70f45c943dc5141305d3fe5f817924879bb"
SCRIPT_SHA = "f31f6a0c211092689d83d813924e8d066ca93568898605271303645dcc66d5ea"
REV = "2d50746aac2d6640a5d955e26264424b93401a28"


def sha(raw): return hashlib.sha256(raw).hexdigest()
def canonical(obj): return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
def read(path): return json.loads(path.read_bytes())
def valid_hash(value): return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def verify_frozen_auditor(base,workspace):
    """These hashes are fixed before the result log is first opened."""
    frozen=read(base/"FROZEN_AUDITOR_SHA256SUMS.json")
    for name,digest in frozen.items():
        assert sha((base/name).read_bytes())==digest, "frozen auditor changed: "+name
    contract=read(base/"audit_contract.json")
    assert (contract["run_id"],contract["job_id"],contract["producer_commit"],contract["producer_tree"])==(RUN,JOB,COMMIT,TREE)
    for rel,digest in contract["input_sha256"].items():
        assert sha((workspace/rel).read_bytes())==digest, "pinned metadata/source changed: "+rel
    return contract


def validate_metadata_inputs(plan,manifest,catalog,prior_state,workspace):
    rows=manifest["rows"]; ids={r["id"] for r in rows}
    assert len(rows)==len(ids)==612 and manifest["count"]==612
    assert manifest["catalog_sha256"]==plan["catalog_sha256"]=="7c31b6ad5ee653caed1a221e26af16782eae6b4526ef6dfda1b2b1c285d53adc"
    assert manifest["source_revision"]==plan["dataset_revision"]==catalog["revision"]==REV
    assert catalog["source_annotation_sha256"]==plan["annotation_sha256"]
    by={r["id"]:r for r in catalog["rows"]}
    assert len(by)==8459 and collections.Counter(r["split"] for r in by.values())=={"train":6747,"dev":898,"test":814}
    cal=set(plan["historical_calibration_recordings"]);assert len(cal)==6
    excluded=read(workspace/"t52d/repo_files/tools/t52d_excluded_t51_selection.json")
    assert len(excluded["fit_ids"])==4150 and len(excluded["cal_ids"])==144
    assert not(ids & (set(excluded["fit_ids"])|set(excluded["cal_ids"])))
    for row in rows:
        assert row["split"]==by[row["id"]]["split"]=="train"
        assert row["video_ref"] not in cal
        assert all(row[k]==by[row["id"]][k] for k in ("id","split","video_ref","start","end","fps","n_frames","pose_file"))
        seconds=int(row["n_frames"])/float(row["fps"])
        stratum="below_1.3_seconds" if seconds<1.3 else "above_20_seconds" if seconds>20 else "1.3_to_20_seconds"
        assert seconds==row["native_seconds_from_metadata"] and stratum==row["duration_stratum"]
    assert sum(int(r["n_frames"]) for r in rows)==423585
    assert len({r["video_ref"] for r in rows})==43
    assert collections.Counter(r["duration_stratum"] for r in rows)==plan["expected_duration_strata"]
    ledger=read(workspace/"t50/cohort_audit/clip_exposure_ledger.json")
    previous={i for i,r in ledger.items() if r["split"]=="train" and r["source_observed_by"]}
    previous_recordings={r["recording"] for r in ledger.values() if r["split"]=="train" and r["source_observed_by"]}
    t50d=read(workspace/"t50/transport_recovery/completed/receipts.json")
    assert len(t50d)==233 and all(r["source_bytes_received"] and r["status"]=="decoded_validated" for r in t50d)
    added={r["id"] for r in t50d};assert len(added)==233 and not(added & previous)
    known=previous|added
    state=prior_state["LSA_T_data_state_after_T50D"]
    assert len(previous)==5298 and len(known)==state["known_TRAIN_source_receipt_clips_after"]==5531
    assert len(previous_recordings)==51 and {r["video_ref"] for r in rows} <= previous_recordings
    assert not(ids & known)
    fit={i for i,r in by.items() if r["split"]=="train" and r["video_ref"] not in cal}
    assert len(fit)==5949 and fit-known==ids
    assert len(fit-known)==state["FIT_without_known_source_receipt_after"]==612
    assert 6747-len(known)==state["TRAIN_without_known_source_receipt_after"]==1216
    assert state["history_complete"] is False and state["nonempty_signer_identifiers"]==0
    return known,fit


def validate_transport(transport,receipts,summary,protocol):
    expected={"request_attempts","retries","cooldowns","successful_downloads","wait_seconds","http_statuses",
              "requests_per_second","max_attempts","per_download_retry_window_seconds","socket_timeout_seconds",
              "body_budget_bytes","body_bytes_charged","body_bytes_returned","failed_read_reservations_bytes",
              "remaining_body_budget_bytes","read_chunk_bytes","scope"}
    assert set(transport)==expected
    counts=("request_attempts","retries","cooldowns","successful_downloads","body_budget_bytes","body_bytes_charged",
            "body_bytes_returned","failed_read_reservations_bytes","remaining_body_budget_bytes","read_chunk_bytes")
    assert all(type(transport[k]) is int and transport[k]>=0 for k in counts)
    assert transport["body_budget_bytes"]==8000000000 and transport["read_chunk_bytes"]==1048576
    assert transport["body_bytes_charged"]==transport["body_bytes_returned"]+transport["failed_read_reservations_bytes"]
    assert transport["body_bytes_charged"]+transport["remaining_body_budget_bytes"]==8000000000
    assert 0<=transport["body_bytes_charged"]<=8000000000
    assert transport["body_bytes_returned"]>=summary["source_bytes_total"]
    assert transport["failed_read_reservations_bytes"]<=transport["request_attempts"]*1048576
    assert "not a total network-traffic bound" in transport["scope"]
    received=[r for r in receipts if r["source_bytes_received"]]
    assert transport["successful_downloads"]==len(received)
    assert sum(r["attempts"] for r in received)<=transport["request_attempts"]<=612*4
    assert sum(r["attempts"]-1 for r in received)<=transport["retries"]<=612*3
    assert transport["retries"]<=transport["request_attempts"]
    assert all(re.fullmatch(r"[1-5][0-9]{2}",k) and type(v) is int and v>0 for k,v in transport["http_statuses"].items())
    assert sum(transport["http_statuses"].values())<=transport["request_attempts"]
    assert math.isfinite(transport["wait_seconds"]) and transport["wait_seconds"]>=0
    for k,v in (("requests_per_second",2),("max_attempts",4),("per_download_retry_window_seconds",180),("socket_timeout_seconds",45)):
        assert transport[k]==v and protocol[k]==v
    # The meter has no in-flight reservation once all futures completed. Source
    # bytes on failed reads cannot be reconstructed, so their reservations remain.
    return {"source_response_bytes_received":summary["source_bytes_total"],
            "final_body_bytes_returned":transport["body_bytes_returned"],
            "returned_body_bytes_not_in_complete_source_receipts":transport["body_bytes_returned"]-summary["source_bytes_total"],
            "failed_read_reservations_bytes":transport["failed_read_reservations_bytes"],
            "charged_bytes":transport["body_bytes_charged"],"remaining_bytes":transport["remaining_body_budget_bytes"],
            "total_network_traffic_bound_claimed":False,
            "rate_scope":"configured original source-attempt starts, not redirected HTTP requests or packet timing"}


def write_closure(out,report,summary,delta,hashes):
    text=f'''# T52D: cierre de cobertura de fuentes FIT

Ejecución real: [{RUN}](https://github.com/GatDeguin/repos_train/actions/runs/{RUN}),
job [{JOB}](https://github.com/GatDeguin/repos_train/actions/runs/{RUN}/job/{JOB}).
Productor `{COMMIT}`; árbol `{TREE}`.

## Resultado medido

- {summary["receipts"]}/612 recibos en el orden fijado; {summary["source_bytes_received"]} cuerpos completos recibidos.
- {summary["decoded_and_annotation_validated"]}/612 fuentes decodificadas y concordantes con frames/FPS de catálogo.
- {summary["source_bytes_total"]:,} bytes de fuente; {summary["frames_decoded"]:,} frames decodificados.
- {summary["no_hand_observed_among_decoded"]} clips sin manos observadas; se conservaron en el denominador.
- Pared {summary["wall_seconds"]}s; CPU {summary["cpu_seconds"]}s; RSS máximo {summary["peak_rss_bytes"]:,} bytes.
- {summary["transport"]["request_attempts"]} intentos; {summary["transport"]["retries"]} reintentos.
- Conclusión GitHub: run `{report["run_conclusion"]}`, job `{report["job_conclusion"]}`.

Se verificaron los hashes de protocol, receipts, transport y summary reconstruidos
como JSON canónico UTF-8 con newline, sus denominadores, catálogo y helpers fijados.
La comprobación local valida recibos y consistencia; las arrays originales fueron
comprobadas por el decoder real en el runner y luego descartadas. No se reabrieron.

## Cobertura acumulada y límites

El ledger conocido pasa de {delta["prior_train_known_source_receipts"]} a
{delta["updated_train_known_source_receipts"]}/6.747 recibos TRAIN. Dentro del FIT
que excluye las seis grabaciones CAL hay {delta["updated_fit_known_source_receipts"]}/5.949
recibos conocidos; faltan {delta["updated_fit_without_known_source_receipt"]}.
Quedan {delta["remaining_unknown_TRAIN_in_CAL_recordings"]} fuentes TRAIN sin recibo
en CAL, fuera de esta adquisición.

Esto no acredita una historia completa, nuevas identidades de señante, nuevas
admisiones de entrenamiento ni una reserva ciega. Los {delta["known_historical_training_admitted_clips_unchanged"]}
clips de entrenamiento conocidos históricamente no cambian por esta tarea.
DEV/TEST permanecieron fuera de las descargas y no se pidió el CSV de captions.

Los archivos y arrays son **NO persistentes**. La eliminación del directorio
privado y las limpiezas individuales están registradas. La lista de artifacts de
esta ejecución está vacía. Los recibos no son un cache reutilizable.

El contador cargó {summary["transport"]["body_bytes_charged"]:,} bytes de reads finales,
incluyendo {summary["transport"]["failed_read_reservations_bytes"]:,} bytes reservados por reads fallidos.
Reconcilia éxitos con bytes reales y queda dentro de8.000.000.000. No mide tráfico
total de red: excluye cabeceras/TLS y cuerpos internos de redirects/errores.

**No se entrenó ni evaluó un modelo y no se midió mejora semántica.** La evidencia
habilita decidir una futura adquisición con persistencia autorizada y un objetivo
de aprendizaje definido; no demuestra traducción fiel ni cámara en tiempo real.

## Evidencia

Log SHA256: `{report["job_log_sha256"]}`.
Recibos SHA256: `{hashes["receipts.json"]}`.
Resumen SHA256: `{hashes["summary.json"]}`.
El manifiesto AUDIT_OUTPUT_SHA256SUMS.json cubre los archivos reconstruidos y
reportes. El auditor y su contrato fueron fijados antes de abrir este log.
'''
    (out/"README_T52D_CLOSURE.md").write_text(text,encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    base = pathlib.Path(__file__).resolve().parent
    p.add_argument("--input-dir", type=pathlib.Path, default=base / "input")
    p.add_argument("--out", type=pathlib.Path, default=base / "completed")
    p.add_argument("--plan", type=pathlib.Path, default=base.parent / "repo_files/tools/t52d_recovery_plan.json")
    p.add_argument("--workspace", type=pathlib.Path, default=base.parents[1])
    a = p.parse_args(); out = a.out
    if not __debug__: raise RuntimeError("audit must run without optimization")
    contract = verify_frozen_auditor(base,a.workspace)
    raw = (a.input_dir / "job.log").read_bytes()
    logs = raw.decode("utf-8", errors="strict")
    assert "\ufffd" not in logs, "decoded log contains Unicode replacement characters"
    run = read(a.input_dir / "run_final.json"); job = read(a.input_dir / "job_final.json")
    artifacts = read(a.input_dir / "artifact_listing.json")
    assert artifacts["artifacts"] == []
    assert artifacts.get("total_count",0)==0
    assert run["id"] == RUN and job["id"] == JOB and job["run_id"] == RUN
    assert run["head_sha"] == COMMIT
    # The connector's job summary omits head_sha; bind it to this exact run_id.
    if "head_sha" in job:
        assert job["head_sha"] == COMMIT
    assert run["head_commit"]["tree_id"] == TREE
    assert run["status"] == job["status"] == "completed"
    assert run["run_attempt"] == 1 and run["head_branch"] == "lsat-t52d-fit-coverage"
    plan_bytes = a.plan.read_bytes(); assert sha(plan_bytes) == PLAN_SHA
    plan = json.loads(plan_bytes)
    manifest = read(a.plan.parent / plan["manifest_file"])
    expected = {r["id"]: r for r in manifest["rows"]}
    catalog = read(a.workspace / "t50/cohort_audit/input/catalog_lsat.json")
    prior_state = read(a.workspace / "t51/data_closure/T50D_DATA_STATE.json")
    prior_known,fit_catalog = validate_metadata_inputs(plan,manifest,catalog,prior_state,a.workspace)
    assert len(expected) == 612 and plan["expected_count"] == 612
    found = collections.defaultdict(list)
    pattern = re.compile(r"(?<![A-Za-z0-9_])T52D_(PROTOCOL|RECEIPT|SUMMARY|HASHES) (\{.*\})$")
    for n, line in enumerate(logs.splitlines(), 1):
        match = pattern.search(line)
        if match:
            found[match.group(1)].append((n, json.loads(match.group(2))))
    for label in ("PROTOCOL", "SUMMARY", "HASHES"):
        assert len(found[label]) == 1, (label, len(found[label]))
    protocol, summary, hashes = (found[k][0][1] for k in ("PROTOCOL", "SUMMARY", "HASHES"))
    receipts = [value for _, value in found["RECEIPT"]]
    assert len(receipts) == 612
    assert [r["id"] for r in receipts] == list(expected)
    assert len({r["id"] for r in receipts}) == 612
    objects = {"protocol.json": protocol, "receipts.json": receipts,
               "transport.json": summary["transport"], "summary.json": summary}
    assert set(hashes) == set(objects)
    reconstructed = {name: canonical(value) for name, value in objects.items()}
    for name, data in reconstructed.items():
        assert valid_hash(hashes[name]) and sha(data) == hashes[name], name
    assert protocol["plan_sha256"] == PLAN_SHA and protocol["script_sha256"] == SCRIPT_SHA
    assert protocol["github_sha"]==COMMIT and protocol["base_commit"]==plan["base_commit"]
    assert protocol["body_budget_helper_sha256"]=="34b6b150bb9f6d88d0071801608e51a1666f23a37a85b6d89bfae392a26dbbe2"
    assert protocol["frozen_manifest_sha256"]==plan["manifest_sha256"]
    assert protocol["excluded_T51_selection_sha256"]==plan["excluded_selection_sha256"]
    assert protocol["catalog_sha256"]==plan["catalog_sha256"] and protocol["annotation_sha256"]==plan["annotation_sha256"]
    assert protocol["source_helper_sha256"] == plan["source_helper_sha256"]
    assert protocol["source_revision"] == REV and protocol["planned"] == 612
    assert protocol["catalog_frames"]==423585 and protocol["limits"]==plan["limits"]
    assert protocol["recordings"]==dict(collections.Counter(r["video_ref"] for r in expected.values()))
    assert protocol["duration_strata"]==plan["expected_duration_strata"]
    assert protocol["T51_FIT_CAL_clip_overlap"]==protocol["CAL_recording_overlap"]==protocol["DEV_TEST_clip_overlap"]==0
    assert protocol["projected_source_bytes_not_observed"]==3688804836
    assert protocol["maximum_projected_source_bytes_not_observed"]==23428373
    assert protocol["byte_limit_per_source"]==33554432 and protocol["body_budget_bytes"]==8000000000
    assert protocol["scheduling_budget_seconds"]==1200 and protocol["dry_run"] is False
    assert protocol["no_new_signer_or_blind_reserve_claim"] is True
    guard=protocol["memory_guard"]
    assert guard["limit_type"]=="Linux RLIMIT_AS" and guard["threads_environment"]=={"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}
    assert guard["address_space_limit_bytes"]==(2147483648 if guard["previous_hard_limit"]==-1 else min(2147483648,guard["previous_hard_limit"]))
    assert 0<guard["address_space_limit_bytes"]<=2147483648 and protocol["platform"].startswith("Linux")
    assert protocol["dependencies"] == {"numpy": "2.3.5", "pose-format": "0.15.0"}
    assert protocol["python"].startswith("3.13.")
    assert protocol["workers"] == 2 and protocol["requests_per_second"] == 2
    assert not any(protocol[k] for k in ("quality_filter_applied", "source_data_persisted", "artifact_upload", "cache_upload"))
    allowed_receipt = {"id", "recording", "split", "annotation_frames", "annotation_fps", "source_revision",
                       "source_bytes_received", "binary_validated", "decoded", "attempts", "source_sha256",
                       "observed_frames", "observed_fps", "source_data_persisted", "source_bytes", "decoded_diagnostics",
                       "frame_count_matches", "fps_matches", "status", "elapsed_seconds", "error_type", "error_code",
                       "error_message_sha256", "http_status", "transient_source_removed", "catalog_native_seconds",
                       "projected_bytes_from_prior_format", "cleanup_error_type"}
    allowed_diag = {"frames", "fps", "source_dimensions", "shape_xy", "shape_face_xy", "mask_statistics",
                    "frames_any_hand", "no_hand_observed", "no_geometry_observed", "finite_and_masked_zero_contract",
                    "array_sha256", "quality_filter_applied"}
    array_names = {"xy", "mask", "confidence", "z_source", "z_mask", "face_xy", "face_mask",
                   "face_confidence", "face_z_source", "face_z_mask", "source_dimensions"}
    by_recording = collections.defaultdict(list)
    for r in receipts:
        assert set(r) <= allowed_receipt, r["id"]
        metadata = expected[r["id"]]
        assert r["split"] == metadata["split"] == "train"
        assert r["recording"] == metadata["video_ref"]
        assert r["recording"] not in plan["historical_calibration_recordings"]
        assert r["annotation_frames"] == int(metadata["n_frames"])
        assert r["annotation_fps"] == float(metadata["fps"])
        assert r["source_revision"] == REV and r["source_data_persisted"] is False
        assert r["catalog_native_seconds"]==int(metadata["n_frames"])/float(metadata["fps"])
        assert r["projected_bytes_from_prior_format"]==14213+8688*int(metadata["n_frames"])
        assert type(r["transient_source_removed"]) is bool
        assert all(type(r[k]) is bool for k in ("source_bytes_received","binary_validated","decoded","source_data_persisted"))
        assert r["status"] in {"decoded_validated","not_attempted_budget_exhausted","transport_failed","transient_storage_failed",
                               "binary_validation_failed","decode_failed","annotation_validation_failed","transient_cleanup_failed"}
        if "error_message_sha256" in r: assert valid_hash(r["error_message_sha256"])
        for key in ("error_type","error_code","cleanup_error_type"):
            if key in r: assert re.fullmatch(r"[A-Za-z0-9_]{1,160}",r[key])
        assert math.isfinite(r["elapsed_seconds"]) and r["elapsed_seconds"] >= 0
        if r["source_bytes_received"]:
            assert valid_hash(r["source_sha256"])
            assert 0 < r["source_bytes"] <= 32 * 1024 * 1024
            assert isinstance(r["attempts"], int) and 1 <= r["attempts"] <= 4
        else:
            assert r["source_sha256"] is None and r["attempts"] is None
            assert r["observed_frames"] is None and r["observed_fps"] is None
            assert r["decoded"] is False and "decoded_diagnostics" not in r
        if r["decoded"]:
            assert r["source_bytes_received"] is True and r["binary_validated"] is True
            d = r["decoded_diagnostics"]
            assert set(d) == allowed_diag
            n = d["frames"]
            assert isinstance(n, int) and n > 0
            assert d["shape_xy"] == [n, 75, 2] and d["shape_face_xy"] == [n, 468, 2]
            assert r["observed_frames"] == n and r["observed_fps"] == d["fps"]
            assert math.isfinite(d["fps"]) and d["fps"] > 0
            assert len(d["source_dimensions"]) == 2 and all(math.isfinite(v) and v > 0 for v in d["source_dimensions"])
            assert d["finite_and_masked_zero_contract"] is True and d["quality_filter_applied"] is False
            assert set(d["array_sha256"]) == array_names and all(valid_hash(v) for v in d["array_sha256"].values())
            assert set(d["mask_statistics"]) == {"body", "left_hand", "right_hand", "face"}
            for key, points in (("body", 33), ("left_hand", 21), ("right_hand", 21), ("face", 468)):
                stats = d["mask_statistics"][key]
                assert set(stats) == {"valid_points", "total_points", "frames_any_point", "frames_all_points"}
                assert all(type(value) is int for value in stats.values())
                assert stats["total_points"] == n * points
                assert 0 <= stats["valid_points"] <= stats["total_points"]
                assert 0 <= stats["frames_all_points"] <= stats["frames_any_point"] <= n
                assert stats["valid_points"]>=max(stats["frames_any_point"],stats["frames_all_points"]*points)
                assert stats["valid_points"]<=stats["frames_all_points"]*points+(stats["frames_any_point"]-stats["frames_all_points"])*(points-1)
            left = d["mask_statistics"]["left_hand"]["frames_any_point"]
            right = d["mask_statistics"]["right_hand"]["frames_any_point"]
            assert max(left, right) <= d["frames_any_hand"] <= min(n, left + right)
            assert d["no_hand_observed"] == (d["frames_any_hand"] == 0)
            assert d["no_geometry_observed"] == all(s["valid_points"]==0 for s in d["mask_statistics"].values())
            assert r["frame_count_matches"] == (n == r["annotation_frames"])
            assert r["fps_matches"] == (abs(d["fps"] - r["annotation_fps"]) <= .05)
        else:
            assert r["observed_frames"] is None and r["observed_fps"] is None
        if r["status"] == "decoded_validated":
            assert all(r[k] for k in ("source_bytes_received", "binary_validated", "decoded", "frame_count_matches", "fps_matches"))
            assert r["transient_source_removed"] is True
        if r["status"]=="not_attempted_budget_exhausted":
            assert not r["source_bytes_received"] and r["elapsed_seconds"]==0
        if r["status"]=="annotation_validation_failed":
            assert r["decoded"] and not(r["frame_count_matches"] and r["fps_matches"])
        by_recording[r["recording"]].append(r)
    received = [r for r in receipts if r["source_bytes_received"]]
    decoded = [r for r in receipts if r["decoded"]]
    validated = [r for r in receipts if r["status"] == "decoded_validated"]
    independently_recomputed = {
        "planned": 612, "receipts": len(receipts), "source_bytes_received": len(received),
        "source_bytes_total": sum(r["source_bytes"] for r in received), "decoded": len(decoded),
        "decoded_and_annotation_validated": len(validated), "not_fully_validated": 612 - len(validated),
        "statuses": dict(collections.Counter(r["status"] for r in receipts)),
        "frames_decoded": sum(r["observed_frames"] for r in decoded),
        "no_hand_observed_among_decoded": sum(r["decoded_diagnostics"]["no_hand_observed"] for r in decoded),
        "by_recording": {ep: {"planned": len(v), "source_bytes_received": sum(r["source_bytes_received"] for r in v),
                               "decoded_validated": sum(r["status"] == "decoded_validated" for r in v)} for ep, v in sorted(by_recording.items())},
    }
    assert all(summary[k] == v for k, v in independently_recomputed.items())
    assert summary["private_source_directory_removed"] is True
    assert summary["all_per_source_transient_files_removed"]==all(r["transient_source_removed"] for r in receipts)
    assert summary["memory_guard"]==guard and summary["T51_FIT_CAL_clip_overlap"]==0
    assert summary["complete_frozen_612_source_coverage"]==(len(validated)==612)
    assert summary["global_annotations_CSV_requested"] is False
    assert all(math.isfinite(summary[k]) and summary[k]>=0 for k in ("wall_seconds","cpu_seconds","peak_rss_bytes"))
    assert 0<summary["peak_rss_bytes"]<=guard["address_space_limit_bytes"]
    assert sum(r["elapsed_seconds"] for r in receipts)<=2*summary["wall_seconds"]+.01
    assert not any(summary[k] for k in ("quality_filter_applied", "source_data_persisted", "corpus_cache_completed",
                                       "new_signers_claimed", "model_training_performed", "model_inference_performed",
                                       "DEV_or_TEST_pose_or_text_requested", "caption_requested"))
    assert summary["transport"]["successful_downloads"] == len(received)
    body_accounting=validate_transport(summary["transport"],receipts,summary,protocol)
    if len(validated) == 612:
        assert run["conclusion"] == job["conclusion"] == "success"
    else:
        assert run["conclusion"] == job["conclusion"] == "failure"
    unique_sources = collections.defaultdict(list)
    for r in received: unique_sources[r["source_sha256"]].append(r["id"])
    out.mkdir(parents=True,exist_ok=False)
    for name, data in reconstructed.items(): (out / name).write_bytes(data)
    (out / "producer_SHA256SUMS.json").write_bytes(canonical(hashes))
    report = {
        "run_id": RUN, "job_id": JOB, "producer_commit": COMMIT, "producer_tree": TREE,
        "run_url": f"https://github.com/GatDeguin/repos_train/actions/runs/{RUN}",
        "job_url": f"https://github.com/GatDeguin/repos_train/actions/runs/{RUN}/job/{JOB}",
        "run_status": run["status"], "run_conclusion": run["conclusion"], "job_conclusion": job["conclusion"],
        "job_log_utf8_bytes": len(raw), "job_log_sha256": sha(raw), "log_unicode_replacement_characters": 0,
        "log_representation": "Exact UTF-8 encoding of decoded text returned by the GitHub job-log connector, with no newline normalization or extra newline. Original wire encoding is not separately attested.",
        "reconstructed_producer_hashes_verified": hashes,
        "frozen_auditor_sha256":sha(pathlib.Path(__file__).read_bytes()),
        "frozen_audit_contract_sha256":sha((base/"audit_contract.json").read_bytes()),
        "frozen_auditor_manifest_sha256":sha((base/"FROZEN_AUDITOR_SHA256SUMS.json").read_bytes()),
        "receipt_denominator": 612, "exact_plan_ids_order_and_metadata": True,
        "recording_CAL_DEV_TEST_overlap": 0, "metadata_schema_contains_no_corpus_arrays_or_captions": True,
        "github_artifacts_found": len(artifacts["artifacts"]),
        "unique_source_hashes": len(unique_sources),
        "duplicate_source_hash_groups": {h: ids for h, ids in unique_sources.items() if len(ids) > 1},
        "recomputed_summary": independently_recomputed,
        "source_fps_counts": dict(collections.Counter(str(r["observed_fps"]) for r in decoded)),
        "array_validation_scope": "Real source arrays were decoded and validated inside the producer runner. This local replay verifies recorded contracts, metadata coherence and hashes, not the deleted arrays themselves.",
        "source_data_persisted": False, "model_semantic_improvement_measured": False,
        "body_read_accounting":body_accounting,
        "observed_sources_matching_prior_byte_projection":sum(r["source_bytes"]==r["projected_bytes_from_prior_format"] for r in received),
        "source_byte_projection_scope":"This comparison is diagnostic; producer acceptance was based on actual binary/decoder/clock contracts, not the projected byte formula",
        "wall_seconds_producer_reported": summary["wall_seconds"], "cpu_seconds_producer_reported": summary["cpu_seconds"],
        "peak_rss_bytes_producer_reported": summary["peak_rss_bytes"],
        "receipt_latency_seconds": {"min": min(r["elapsed_seconds"] for r in receipts),
                                    "median": statistics.median(r["elapsed_seconds"] for r in receipts),
                                    "mean": statistics.mean(r["elapsed_seconds"] for r in receipts),
                                    "max": max(r["elapsed_seconds"] for r in receipts)},
    }
    (out / "audit_report.json").write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    def dump(name, value):
        (out / name).write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    diagnostics = [r["decoded_diagnostics"] for r in decoded]
    total_frames = sum(d["frames"] for d in diagnostics)
    components = {key: {field: sum(d["mask_statistics"][key][field] for d in diagnostics)
                        for field in ("valid_points", "total_points", "frames_any_point", "frames_all_points")}
                  for key in ("body", "left_hand", "right_hand", "face")}
    for stats in components.values():
        stats["point_coverage"] = stats["valid_points"] / stats["total_points"] if stats["total_points"] else None
        stats["frame_any_point_coverage"] = stats["frames_any_point"] / total_frames if total_frames else None
    hand_any = sum(d["frames_any_hand"] for d in diagnostics)
    no_hand = [{"id": r["id"], "frames": r["observed_frames"],
                "no_geometry_observed": r["decoded_diagnostics"]["no_geometry_observed"],
                "mask_statistics": r["decoded_diagnostics"]["mask_statistics"], "source_sha256": r["source_sha256"]}
               for r in decoded if r["decoded_diagnostics"]["no_hand_observed"]]
    dump("source_availability_diagnostics.json", {
        "source_frames": total_frames, "frames_any_hand": hand_any,
        "frames_both_hands": components["left_hand"]["frames_any_point"] + components["right_hand"]["frames_any_point"] - hand_any,
        "any_hand_frame_coverage": hand_any / total_frames if total_frames else None,
        "components": components, "no_hand_clips": no_hand,
        "interpretation": "Source-decoder availability diagnostics only, not class accuracy or semantic fidelity. No quality threshold was used to remove receipts.",
    })
    new = {r["id"] for r in received}
    assert not(new & prior_known)
    updated = prior_known | new
    state = prior_state["LSA_T_data_state_after_T50D"]
    delta = {
        "scope":"Known source-response receipt ledger; not all historical arrays revalidated, persisted cache, or training admission",
        "prior_data_state_sha256":contract["input_sha256"]["t51/data_closure/T50D_DATA_STATE.json"],
        "fixed_pending_manifest_sha256":plan["manifest_sha256"],
        "new_receipts_sha256":hashes["receipts.json"],"newly_recorded_source_ids":sorted(new),
        "new_source_response_receipts":len(new),"new_fully_decoded_validated_sources":len(validated),
        "new_received_without_complete_validation":len(received)-len(validated),
        "prior_train_known_source_receipts":len(prior_known),
        "updated_train_known_source_receipts":len(updated),"train_catalog_total":6747,
        "updated_train_without_known_source_receipt":6747-len(updated),
        "prior_fit_without_known_source_receipt":state["FIT_without_known_source_receipt_after"],
        "updated_fit_without_known_source_receipt":len(fit_catalog-updated),
        "updated_fit_known_source_receipts":len(fit_catalog & updated),"FIT_catalog_excluding_CAL_recordings":len(fit_catalog),
        "remaining_unknown_TRAIN_in_CAL_recordings":6747-len(updated)-len(fit_catalog-updated),
        "known_historical_training_admitted_clips_unchanged":state["known_historical_training_admitted_clips_unchanged"],
        "TRAIN_recordings_with_known_source_exposure_unchanged":51,
        "new_blind_recording_or_signer_claim":False,"source_arrays_persisted_by_T52D":False,
        "new_training_admissions":0,"model_training_performed":False,"semantic_improvement_measured":False,
        "exposure_history_complete":False,"signer_identities_known":False,
        "official_DEV_TEST_sources_requested":False,
        "official_TEST_policy":"814 clips / 5 recordings excluded; no assertion of complete historical blindness",
    }
    dump("exposure_delta.json",delta)
    write_closure(out,report,summary,delta,hashes)
    output_hashes={p.name:sha(p.read_bytes()) for p in sorted(out.iterdir()) if p.is_file()}
    dump("AUDIT_OUTPUT_SHA256SUMS.json",output_hashes)
    print(json.dumps({k: v for k, v in report.items() if k not in ("recomputed_summary", "duplicate_source_hash_groups")}, ensure_ascii=False))


if __name__ == "__main__": main()
