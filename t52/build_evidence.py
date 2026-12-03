"""Package a completed T52 audit and its private inputs without duplicating Git code.

This runs only after authenticated recovery and a successful independent audit.
The explicit allowlist excludes corpus arrays, media and the recovery key.
"""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "t52"
PRODUCER = "0362510b6bc07471b1bec4161e3aef3bb889c45d"
RUN = 47039823279
JOB = 144025057087


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closure-commit", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "deliverables/SLT_LSA_T52_evidencia_reproducible.zip")
    args = parser.parse_args()
    assert re.fullmatch(r"[0-9a-f]{40}", args.closure_commit)
    recovery = HERE / "recovery"
    receipt = read(recovery / "recovery_receipt.json")
    assert receipt["complete_experiment_verified"] and receipt["experiment_status"] == "complete"
    assert (receipt["producer_sha"], receipt["run_id"], receipt["job_id"]) == (PRODUCER, RUN, JOB)
    audit_path = HERE / "postrun_audit/completed_t52_audit.json"
    audit = read(audit_path)
    assert audit["status"] == "PASS" and audit["producer_commit"] == PRODUCER
    assembly = read(recovery / "assembly_receipt.json")
    assert assembly["eight_shards_verified"] and assembly["source_sha256"] == receipt["log_sha256"]

    sources = {
        receipt["artifact_name"]: recovery / receipt["artifact_name"],
        "prior/SLT_LSA_T51_CAL_pesos_evidencia_privada.zip": ROOT / "t51/recovery/SLT_LSA_T51_CAL_pesos_evidencia_privada.zip",
        "parents/t41/fit_acquisition.json": ROOT / "t50/cohort_audit/input/t41/fit_acquisition.json",
        "parents/t42_frozen/cal_acquisition.json": ROOT / "t50/cohort_audit/input/t42_frozen/cal_acquisition.json",
        "parents/t42_tokenizer_only.zip": recovery / "t51_bundle_replay/parents/t42_tokenizer_only.zip",
        "audit/completed_t52_audit.json": audit_path,
        "transport/recovery_receipt.json": recovery / "recovery_receipt.json",
        "transport/assembly_receipt.json": recovery / "assembly_receipt.json",
        "transport/jobs_final.json": recovery / "jobs_final.json",
        "transport/run_final.json": recovery / "run_final.json",
        "transport/artifacts_final.json": recovery / "artifacts_final.json",
        "transport/run_47039823279_job_144025057087.log": recovery / "run_47039823279_job_144025057087.log",
        "transport/persistence_receipt.json": recovery / "persistence_receipt.json",
        "verification/stable_preservation.json": recovery / "stable_preservation.json",
        "verification/t51_bundle_replay_receipt.json": recovery / "t51_bundle_replay_receipt.json",
        "publication_receipt.json": HERE / "publication_receipt.json",
        "prepared_audit_publication_receipt.json": HERE / "prepared_audit_publication_receipt.json",
        "transport/producer_jobs_at_auditor_publication.json": recovery / "producer_jobs_at_auditor_publication.json",
        "run_receipt.json": HERE / "run_receipt.json",
    }
    logs = sorted((recovery / "relay_logs").glob("job_*.log"))
    assert len(logs) == 8
    sources.update({"transport/relays/"+p.name: p for p in logs})
    payload = {}
    for name, path in sources.items():
        assert not name.endswith((".pem", ".npz", ".npy", ".pose", ".mp4", ".avi", ".py"))
        assert path.is_file(), str(path)
        payload[name] = path.read_bytes()
    assert sha(payload[receipt["artifact_name"]]) == receipt["artifact_sha256"]
    assert sha(payload["prior/SLT_LSA_T51_CAL_pesos_evidencia_privada.zip"]) == "c83e81639fe51773481d1853aad234131d5f1d4a44c245f6423d6eb22ee842be"
    assert sha(payload["parents/t41/fit_acquisition.json"]) == "1590c744cc90a3b880e13035ca58b76df5a4771cc708396fb4792bf9d07c75bd"
    assert sha(payload["parents/t42_frozen/cal_acquisition.json"]) == "e3c9972cb44bfd9302b6c45484a5b261a6842f185e2d1c7fd231e465d3fc3e24"
    provenance = {
        "stage": "T52", "producer_commit": PRODUCER, "run_id": RUN, "producer_job_id": JOB,
        "closure_commit": args.closure_commit,
        "code_url": "https://github.com/GatDeguin/repos_train/tree/" + args.closure_commit,
        "report_url": "https://github.com/GatDeguin/repos_train/blob/" + args.closure_commit + "/research/T52_RESULTS_AND_STATE.md",
        "included_code": False, "private_key_included": False, "corpus_arrays_included": False,
        "tokenizer_subset_is_original_container": False,
        "tokenizer_subset_member_preserves_original_hash": True,
        "private_text_inside_payload": True,
        "limitations": ["Historical CAL selected checkpoints; not a blind test", "No new certified signer", "No local Torch reinference", "No certified video-factual audit or BERTScore", "Full-clip offline model, no physical camera measurement"],
    }
    payload["EVIDENCE_PROVENANCE.json"] = (json.dumps(provenance, indent=2) + "\n").encode()
    readme = f"""# T52: evidencia privada reproducible

Esta copia corresponde al productor `{PRODUCER}`, run `{RUN}`, job `{JOB}`.
La recuperación autenticada y la auditoría independiente terminaron. Los resultados
y la decisión, con denominadores y controles, están en el
[informe público]({provenance['report_url']}). El código exacto se conserva en el
commit `{args.closure_commit}`; no se duplica en este archivo.

El paquete contiene el ZIP privado original T52 (12 pesos, tokenizador, protocolos,
recibos y predicciones), el padre T51 necesario para la comparación repetida, los
recibos parentales FIT/CAL, un subconjunto del tokenizador T42, la auditoría y los
logs cifrados con sus ocho relays. No contiene la clave privada, videos o arrays
geométricos. Las referencias y predicciones son privadas: no republicar el paquete.

## Auditoría sin red ni entrenamiento

Desde un checkout aislado del commit de cierre, extraer este archivo en
`EVIDENCIA_T52`. Extraer `{receipt['artifact_name']}` en `EVIDENCIA_T52/artifact`
y `prior/SLT_LSA_T51_CAL_pesos_evidencia_privada.zip` en
`EVIDENCIA_T52/prior/artifact`. Ejecutar:

```bash
python t52/postrun_audit/audit_completed_t52.py EVIDENCIA_T52/artifact --parent-inputs EVIDENCIA_T52/parents --parent-tokenizer-zip EVIDENCIA_T52/parents/t42_tokenizer_only.zip --prior-artifact EVIDENCIA_T52/prior/artifact --expected-commit {PRODUCER} --expected-run-id {RUN} --expected-producer-job-id {JOB} --output EVIDENCIA_T52/audit_reproduced.json
```

El SHA256 esperado del informe de auditoría es `{sha(payload['audit/completed_t52_audit.json'])}`.
El ZIP del tokenizador T42 es un subconjunto construido para esta reproducción;
su miembro conserva el hash original, pero no es el contenedor T42 completo.
Reentrenar o reinferir requiere las fuentes y los padres completos del workflow,
preservados por separado. Este paquete permite recomputar métricas y comprobar
contratos; no convierte CAL histórico en evaluación ciega ni demuestra cámara.

## Transporte y alcance

El ZIP original T52 tiene {receipt['artifact_bytes']} bytes y SHA256
`{receipt['artifact_sha256']}`. El log original se reconstruyó sin pérdida desde
ocho partes, con offsets contiguos y SHA256 `{receipt['log_sha256']}`.
Los relays copiaron bytes opacos: no entrenaron ni adquirieron corpus.
El descifrado autenticado se hizo localmente. `SHA256SUMS.json` verifica todos
los miembros de este paquete excepto el propio manifiesto.

La auditoría recalcula WER/CER/exactitud/diversidad/EOS desde las predicciones,
comprueba tokens guardados, pesos, selección, agendas y pares. chrF++/BLEU y tiempos
siguen siendo mediciones del productor. Las discrepancias de negación/dígitos
son diagnósticos léxicos; no certifican hechos frente al video. No hay BERTScore.
Se accedió al CSV global de anotaciones antes de filtrar FIT/CAL; TEST no se usó
para fitting, selección, adquisición geométrica ni métricas de esta ejecución.
"""
    payload["README_T52_EVIDENCIA.md"] = readme.encode()
    manifest = {name: sha(data) for name, data in sorted(payload.items())}
    payload["SHA256SUMS.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError("Refuse to replace an already packaged deliverable")
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in sorted(payload.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 3, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            z.writestr(info, data, compresslevel=9)
    with zipfile.ZipFile(args.output) as z:
        assert set(z.namelist()) == set(payload)
        for name, expected in manifest.items():
            assert sha(z.read(name)) == expected
    out = {"file": str(args.output.resolve()), "bytes": args.output.stat().st_size,
           "sha256": sha(args.output.read_bytes()), "payload_files_verified": len(manifest),
           "closure_commit": args.closure_commit, "private_key_included": False,
           "corpus_arrays_included": False}
    (ROOT / "deliverables/T52_evidence_receipt.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
