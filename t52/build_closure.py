"""Build public T52 aggregates only after authenticated recovery and audit.

Interpretation is supplied separately after observing results. This script never
publishes references, predictions, token strings, source arrays, or private keys.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "t52"
ART = HERE / "recovery/artifact"
OUT = HERE / "research"
PRODUCER = "0362510b6bc07471b1bec4161e3aef3bb889c45d"
CONDITIONS = ("original", "zero", "static", "shuffle", "mask_shuffle", "reverse", "wrong_source", "blank")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(value):
    return f"{100*value:.4f}%"


def main():
    results = read(ART / "results.json")
    protocol = read(ART / "protocol.json")
    frozen = read(ART / "frozen.json")
    ranking = read(ART / "paired_cal.json")
    runtime = read(ART / "runtime.json")
    recovery = read(HERE / "recovery/recovery_receipt.json")
    audit = read(HERE / "postrun_audit/completed_t52_audit.json")
    decision = read(HERE / "decision.json")
    assert recovery["complete_experiment_verified"] and audit["status"] == "PASS"
    assert recovery["producer_sha"] == protocol["github_sha"] == audit["producer_commit"] == PRODUCER
    assert decision["promoted"] is False, "Promotion requires a separate validated release process"
    prior = audit["prior_T51_replay"]
    compact_prior = {
        **{k: v for k, v in prior.items() if k not in ("generation_current_minus_T51", "CE_weights_against_T51", "T42_repeat_against_T51_run")},
        "generation_current_minus_T51": {name: {condition: {k: v for k, v in entry.items() if k != "by_recording"} for condition, entry in conditions.items()} for name, conditions in prior["generation_current_minus_T51"].items()},
        "CE_weights_against_T51": {name: {k: v for k, v in entry.items() if k != "by_tensor"} for name, entry in prior["CE_weights_against_T51"].items()},
        "T42_repeat_against_T51_run": {name: {k: v for k, v in entry.items() if k != "by_recording"} for name, entry in prior["T42_repeat_against_T51_run"].items()},
        "repeated_reference_detail": "Per-recording repeat comparisons and per-tensor identity details retained in the complete private audit; current T52 recording metrics remain in this public state.",
    }
    models = {}
    for name, conditions in results["models"].items():
        original = conditions["original"]
        checkpoint = frozen["models"][name]
        models[name] = {
            "selection": {k: checkpoint[k] for k in ("seed", "arm", "mode", "selected_epoch", "minimum_cal_nll", "parameters", "sha256", "fit_steps", "train_seconds")},
            "conditions": {kind: entry["summary"] for kind, entry in conditions.items()},
            "original_by_recording": original["by_episode"],
            "original_teacher_forced_tokens": {k: v for k, v in original["teacher_forced_tokens"].items() if k != "by_token_id"},
            "paired_source_ranking": {k: ranking[name][k] for k in ("summary", "by_recording", "tie_tolerance_nll", "scope")},
            "executed_integrity_gates": {kind: entry["executed_integrity_gate"] for kind, entry in conditions.items() if "executed_integrity_gate" in entry},
            "original_generation_ms_per_clip_batch32": original["generation_ms_per_clip_batch32"],
            "lexical_diagnostic_original": audit["lexical_diagnostics_original_only"]["models"][name]["summary"],
        }
    state = {
        "stage": "T52 completed and audited", "decision": decision,
        "producer_commit": PRODUCER, "producer_tree": "6c393f555b6c3a1b546879469af0c3abbb06a38e",
        "prepared_auditor_commit": "cb218c421bebf8a8b68842c3ea95ddb4c646e857",
        "run_id": recovery["run_id"], "producer_job_id": recovery["job_id"],
        "source_protocol_sha256": sha(HERE / "repo_files/research/T52_SOURCE_CONTRAST_PROTOCOL.md"),
        "runtime_protocol_sha256": sha(ART / "protocol.json"),
        "prelaunch_manifest_sha256": sha(HERE / "repo_files/research/t52_prelaunch_manifest.json"),
        "cohorts": audit["cohorts"], "models": models,
        "baselines": {name: {"summary": entry["summary"], "by_recording": entry["by_episode"], "max_generation_tokens": entry["max_generation_tokens"]} for name, entry in results["baselines"].items()},
        "objective_comparison_recording_sensitivity": audit["objective_comparison_recording_sensitivity"],
        "prior_T51_replay": compact_prior,
        "tokenizer": protocol["tokenizer"], "max_generation_tokens": protocol["max_generation_tokens"],
        "runtime": runtime,
        "private_artifact": {k: recovery[k] for k in ("artifact_name", "artifact_bytes", "artifact_sha256", "payload_manifest_sha256", "payload_files_verified")},
        "log_sha256": recovery["log_sha256"], "log_bytes": recovery["log_utf8_bytes"],
        "independent_audit": {"sha256": sha(HERE / "postrun_audit/completed_t52_audit.json"), "prepared_manifest_sha256": sha(HERE / "postrun_audit/PREPARED_SHA256SUMS.json"), "checks": audit["checks_passed"], "reports": audit["generation_reports_audited"], "rows": audit["generation_rows_audited"], "recomputed": ["WER", "CER", "exact", "diversity", "EOS", "saved token decodes", "source ranking arithmetic"], "producer_only": ["chrF++", "BLEU", "latency", "token logits", "tokenizer re-encoding"]},
        "preservation": read(HERE / "recovery/stable_preservation.json"),
        "test_used_for_fit_selection_geometry_or_metrics": False,
        "global_annotation_csv_parsed": True, "historical_test_blindness_certified": False,
        "new_signers_certified": False, "BERTScore_computed": False,
        "certified_factual_audit": False, "real_camera_measured": False,
        "main_or_production_modified": False,
        "previous_closure": "f6ac4f77c818da69fb68bcd699393ca5be1e84cb",
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "T52_STATE.json").write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")
    lines = ["# T52: contraste visual de fuente, resultados y estado", "", decision["summary"], "",
             "## Ejecución real y comparación", "",
             f"[Run {recovery['run_id']}](https://github.com/GatDeguin/repos_train/actions/runs/{recovery['run_id']}), job productor `{recovery['job_id']}` (**T52 research**), commit `{PRODUCER}`. Los ocho relays pertenecen al mismo workflow y solo copian el log cifrado; no son entrenamientos adicionales.", "",
             "Se entrenaron 12 redes: CE y CE + contraste de fuente, relaciones/raw/máscaras y reloj, semillas 511203/511204. Cada red tiene 216.144 parámetros y recibió 12 épocas/1.560 actualizaciones sobre los mismos 4.150 FIT de 43 grabaciones. CAL contiene 144 clips de seis grabaciones disjuntas. No hay señantes certificados ni banco nuevo.", "",
             "La CE usa la fuente original en ambos objetivos. El contraste agrega softplus de NLL positiva menos negativa, con máscara común y reloj/duración del anchor, target completo con EOS y peso fijo 1. Los donors tienen referencia distinta y preferentemente la misma grabación; no son contradicciones semánticas certificadas. Los pares no se eligieron por scores ni calidad geométrica.", "",
             "Los 12 checkpoints se eligieron por mínimo NLL CAL y se congelaron antes de ranking pareado, generación y controles. El tokenizador BPE 1.024, ajustado solo en FIT, conserva el hash T51 `26954d6572be6e40737603f5607464243fc85751764705de7659c050ea9538af`; el límite de 123 tokens proviene de FIT. T42 visual/lenguaje se reinfirieron con sus propios pesos, tokenizador y límite 90.", "",
             "Se descargó y parseó el CSV global de anotaciones antes de filtrar. No se usaron targets TEST para fitting/selección ni se adquirió geometría DEV/TEST. CAL es histórico y selecciona checkpoints: las métricas siguientes no constituyen un test ciego.", "",
             "## Generación libre con fuente original", "",
             f"Denominadores: **144 clips, {audit['reference_words']:,} palabras y {audit['reference_characters']:,} caracteres**. WER puede superar 100% por inserciones. No se selecciona retrospectivamente una semilla favorable.", "",
             "| Modelo | Exactas /144 | Ediciones | WER | CER | chrF++ | BLEU-4 | Distintas | EOS /144 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, entry in [(n, r["original"]) for n, r in results["models"].items()] + list(results["baselines"].items()):
        s = entry["summary"]
        lines.append(f"| {name} | {s['exact']} | {s['word_edits']} | {pct(s['wer'])} | {pct(s['cer'])} | {s['chrfpp']:.5f} | {s['bleu4']:.5f} | {s['distinct_predictions']} | {s['eos']} |")
    lines += ["", "## Discriminación condicionada de fuente", "",
              "El ranking utiliza el target completo bajo teacher forcing y máscaras/reloj iguales; mide preferencia entre dos fuentes, no traducción libre. Ties: tolerancia 1e−6 NLL. Crédito: (victorias + 0,5 empates)/144.", "",
              "| Modelo | Victorias | Empates | Derrotas | Crédito | Margen NLL medio |", "|---|---:|---:|---:|---:|---:|"]
    for name, entry in ranking.items():
        s = entry["summary"]
        lines.append(f"| {name} | {s['wins']} | {s['ties']} | {s['losses']} | {pct(s['ranking_half_credit_ties'])} | {s['mean_margin']:.6f} |")
    lines += ["", "## Controles negativos", "",
              "WER sobre las mismas 144 referencias. Vacío se informa antes del gate para mostrar el comportamiento crudo.", "",
              "| Modelo | Original | Cero | Estático | Desordenado | Desorden con máscara fija | Invertido | Otra fuente | Vacío crudo |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, entries in results["models"].items():
        lines.append("| " + name + " | " + " | ".join(pct(entries[k]["summary"]["wer"]) for k in CONDITIONS) + " |")
    lines += ["", "## Interpretación y límites medidos", ""] + ["- " + finding for finding in decision["findings"]]
    lines += ["", "La sensibilidad por las seis grabaciones y los seis cálculos leave-one-recording-out por semilla/modo están en `T52_STATE.json`. Se retiran errores y denominadores de una grabación sin reentrenar ni reseleccionar. Es sensibilidad descriptiva; no validación cruzada, intervalo o significación. Los 144 clips no se consideran observaciones independientes.", "",
              "## Tokens y abstención", "",
              "Top-k y macro-F1 siguientes son de subpalabras con prefijo correcto, no Top-k de señas ni traducciones completas.", "",
              "| Modelo | Top-1 /4718 | Top-3 /4718 | Top-5 /4718 | Macro-F1 tokens | Época | NLL CAL |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, entries in results["models"].items():
        s = entries["original"]["teacher_forced_tokens"]
        m = frozen["models"][name]
        lines.append(f"| {name} | {s['top1']} | {s['top3']} | {s['top5']} | {s['macro_f1_active_tokens']:.6f} | {m['selected_epoch']} | {m['minimum_cal_nll']:.6f} |")
    lines += ["", "Los gates ejecutados, cobertura y precisión exacta condicional están en el estado JSON. La puerta comprueba geometría manual observada; no calibra fidelidad semántica. Los desgloses por grabación y por token están disponibles; no se inventan clases de señas o señantes ausentes de las anotaciones.", "",
              "La auditoría léxica fijada antes de T51 cuenta marcadores autónomos de negación y dígitos. No certifica alcance de negación, equivalencias palabra/cifra, unidades, hechos del video, referentes, omisiones semánticas o alucinaciones. No se calculó BERTScore.", "",
              "## Recursos y evidencia reproducible", "",
              f"Pared del proceso antes de exportar: {runtime['wall_seconds']:.3f} s; CPU usuario {runtime['user_cpu_seconds']:.3f} s y sistema {runtime['system_cpu_seconds']:.3f} s; RSS máximo {runtime['rss_max_kib_linux']:,} KiB. Runtime Linux/Python {runtime['python']}, Torch {runtime['torch']}, NumPy {runtime['numpy']}, {runtime['threads']} hilos. Los tiempos por modelo y de generación están en el estado JSON.", "",
              "La latencia de generación es amortizada con batch 32 y clips completos. No incluye captura ni extracción de una cámara. La media del clip completo inicializa el decoder; esta prueba no demuestra traducción continua causal o tiempo real.", "",
              "El auditor quedó publicado antes de abrir predicciones, mientras el productor seguía activo: commit `cb218c421bebf8a8b68842c3ea95ddb4c646e857`, manifiesto `5ba3e826e7ea9fd832a8ac31db5061cb0462972eb4c8cc8eaa212c6f62eda35b`. Se leyó el manifiesto remoto y se verificó que el cambio documental no disparó otro entrenamiento.", "",
              f"Auditoría independiente: {audit['checks_passed']:,} comprobaciones, {audit['generation_reports_audited']} reportes y {audit['generation_rows_audited']:,} filas; SHA256 `{sha(HERE / 'postrun_audit/completed_t52_audit.json')}`. Recalculó WER/CER/exactitud/diversidad/EOS y decodificó tokens guardados. No reinfirió Torch local ni repitió chrF++/BLEU. Las comprobaciones no son muestras estadísticas adicionales.", "",
              f"ZIP privado original: {recovery['artifact_bytes']:,} bytes, SHA256 `{recovery['artifact_sha256']}`; {recovery['payload_files_verified']} miembros de contenido verificados. Log original reconstruido: {recovery['log_utf8_bytes']:,} bytes, SHA256 `{recovery['log_sha256']}`. Descifrado autenticado local; clave privada nunca enviada al runner ni incluida en el paquete. Los arrays geométricos no se exportaron.", "",
              "Todos los jobs nuevos usan runners estándar en repositorio público, sin servicios de pago ni nuevos artifacts/cache. Los padres T41/T42 existentes se verificaron por hash. La verificación final del run y sus artifacts está entre los recibos privados.", "",
              "## Continuidad y siguiente intervención", "",
              "V6.2, el candidato RGB original y la caché real LSA64 de 3.200 secuencias conservan sus hashes. No se modificaron main ni dependencias de producción. Las métricas de reconocimiento aislado no son comparables con estas métricas de traducción.", "",
              "T50 demostró memorización de 64 FIT (63/64 en las cuatro redes visuales bajo el límite del tokenizador anterior). T51 corrigió la cobertura del tokenizador y entrenó todos los 4.150 FIT, sin mejora semántica robusta. T50D recuperó y decodificó 233 fuentes antes fallidas por HTTP429; quedaron 612 FIT sin recibo conocido, con manifiesto fijado. Esos recibos no constituyen caché geométrica persistente ni mejoras de traducción.", "",
              decision["next_intervention"], "",
              "## Reproducción", "",
              "El código productor está fijado en el commit del run. Los auditores están en `t52/postrun_audit`; `t52/recovery/assemble_t52_logs.py` reconstruye los ocho fragmentos y `recover_t52.py` verifica el envelope, el estado del job y los hashes. `t52/build_closure.py` regenera estos agregados desde el paquete privado y la decisión documentada. `t52/build_evidence.py` reúne los inputs privados de reproducción sin duplicar código Git. Ninguna reproducción aritmética reemplaza evaluación nueva o cámara física.", ""]
    (OUT / "T52_RESULTS_AND_STATE.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({p.name: {"bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(OUT.iterdir()) if p.is_file()}, indent=2))


if __name__ == "__main__":
    main()
