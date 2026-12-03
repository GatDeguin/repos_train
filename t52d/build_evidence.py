"""Package data-coverage receipts and two historical inputs; Git code stays in Git."""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "t52d"
sha = lambda b: hashlib.sha256(b).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--closure-commit", required=True)
    p.add_argument("--output", type=Path, default=ROOT / "deliverables/SLT_LSA_T52D_cobertura_FIT_evidencia.zip")
    args = p.parse_args()
    assert re.fullmatch(r"[0-9a-f]{40}", args.closure_commit)
    completed = HERE / "postrun_audit/completed"
    report = json.loads((completed / "audit_report.json").read_text())
    assert sha((completed / "audit_report.json").read_bytes()) == "5b0e2b83fb7523fd38fa2449156254dfd28054f31505afe72a6d7c8b1a1ddfce"
    inputs = {"inputs/"+name: HERE / "postrun_audit/input" / name for name in ("job.log", "run_final.json", "job_final.json", "artifact_listing.json")}
    inputs.update({
        "private_inputs/clip_exposure_ledger.json": ROOT / "t50/cohort_audit/clip_exposure_ledger.json",
        "private_inputs/t50d_receipts.json": ROOT / "t50/transport_recovery/completed/receipts.json",
    })
    inputs.update({"producer_outputs/"+name: completed / name for name in ("protocol.json", "receipts.json", "transport.json", "summary.json")})
    payload = {name: path.read_bytes() for name, path in inputs.items()}
    assert sha(payload["private_inputs/clip_exposure_ledger.json"]) == "723a6636755900527a5eb57ab7f4e11964255a1fed4ee979b89762e3d16af194"
    assert sha(payload["private_inputs/t50d_receipts.json"]) == "3225ead5736e15031751f1fc024f4baa498dad4918cc5cd919ecf40157242825"
    for name, digest in report["reconstructed_producer_hashes_verified"].items():
        assert sha(payload["producer_outputs/"+name]) == digest
    provenance = {
        "stage": "T52D", "producer_commit": "ac2b5bd6bcd74d4e75cb393306bd99bd978fb938",
        "closure_commit": args.closure_commit, "run_id": 47043853126, "job_id": 144038613933,
        "expected_audit_report_sha256": sha((completed / "audit_report.json").read_bytes()),
        "expected_audit_output_manifest_sha256": sha((completed / "AUDIT_OUTPUT_SHA256SUMS.json").read_bytes()),
        "producer_output_sha256": report["reconstructed_producer_hashes_verified"],
        "source_code_included": False, "source_arrays_or_media_included": False,
        "private_key_included": False, "training_or_inference_performed": False,
        "code_url": "https://github.com/GatDeguin/repos_train/tree/"+args.closure_commit,
        "report_url": "https://github.com/GatDeguin/repos_train/blob/"+args.closure_commit+"/research/T52D_RESULTS_AND_STATE.md",
    }
    payload["EVIDENCE_PROVENANCE.json"] = (json.dumps(provenance, indent=2)+"\n").encode()
    payload["README_T52D_EVIDENCIA.md"] = f"""# T52D: cobertura FIT y evidencia de reproducción

Se recuperaron y decodificaron612/612 fuentes,423.585 frames y3.688.804.836 bytes,
sin reintentos. Los11 clips sin manos observadas se conservaron. El registro
conocido FIT fuera de las seis grabaciones CAL pasó5.337/5.949→5.949/5.949;
TRAIN pasó5.531/6.747→6.143/6.747. Los604 restantes pertenecen a CAL excluido.
El historial sigue declarado incompleto: no se acreditan nuevos señantes.

No hubo entrenamiento, admisiones nuevas ni mejora semántica medida. Las fuentes
y arrays del runner se borraron; este paquete **no es una caché del corpus**.
Contiene logs/recibos, API del run y dos inputs de historial para reproducir la
auditoría. No incluye videos, coordenadas ni clave privada. Mantenerlo privado.

[Informe completo]({provenance['report_url']}).

## Reproducción

Usar un checkout aislado de GatDeguin/repos_train en el commit
`{args.closure_commit}`, con archivos LF. El código y los11 inputs públicos
se conservan en Git; no están duplicados en este ZIP. Extraer el paquete en
`EVIDENCIA_T52D`. Desde Linux/WSL, con un directorio de salida nuevo:

```bash
python3 /ruta/repos_train/t52d/postrun_audit/replay_from_checkout.py --checkout /ruta/repos_train --evidence /ruta/EVIDENCIA_T52D --out /ruta/replay_t52d
```

El adaptador verifica los inputs por SHA256, crea un workspace temporal con
mapping explícito y ejecuta el auditor original congelado, sin red ni corpus.
El SHA256 esperado de `audit_report.json` es
`{provenance['expected_audit_report_sha256']}`; el del manifiesto de todas sus
salidas es `{provenance['expected_audit_output_manifest_sha256']}`.
La reproducción desde un checkout mínimo ya fue probada y sus salidas resultaron
byte idénticas. Este requisito Linux/LF es de la auditoría de bytes; no cambia
la base estable V6.2 Windows/Python3.14.

El log es la codificación UTF-8 exacta del texto devuelto por el conector,
SHA256 `{report['job_log_sha256']}`. Sus cuatro JSON canónicos fueron reconstruidos
y coincidieron con los hashes emitidos por el productor. La auditoría verifica
recibos y coherencia; no reinspecciona los arrays eliminados. El contador mide
cuerpos finales leídos por el wrapper, no todo el tráfico de red.
""".replace("decodificaron612", "decodificaron 612").replace(",423", ", 423").replace("y3.688", "y 3.688").replace("Los11", "Los 11").replace("pasó5", "pasó 5").replace("Los604", "Los 604").replace("los11", "los 11").replace("V6.2 Windows/Python3.14", "V6.2 Windows/Python 3.14").encode()
    manifest = {name:sha(data) for name,data in sorted(payload.items())}
    payload["SHA256SUMS.json"] = (json.dumps(manifest, indent=2)+"\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError("Refuse to replace an existing evidence package")
    with zipfile.ZipFile(args.output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in sorted(payload.items()):
            info = zipfile.ZipInfo(name, (2026,12,3,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o600<<16
            z.writestr(info,data,compresslevel=9)
    with zipfile.ZipFile(args.output) as z:
        assert set(z.namelist()) == set(payload)
        for name,digest in manifest.items():assert sha(z.read(name)) == digest
    receipt={"file":str(args.output.resolve()),"bytes":args.output.stat().st_size,"sha256":sha(args.output.read_bytes()),"payload_files_verified":len(manifest),"closure_commit":args.closure_commit,"source_code_included":False,"source_arrays_or_media_included":False}
    (ROOT/"deliverables/T52D_evidence_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))


if __name__ == "__main__":
    main()
