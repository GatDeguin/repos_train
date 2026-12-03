"""Build public T51 aggregates from immutable private results, without captions."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "t51"
PAYLOAD = HERE / "recovery/artifact"
OUT = HERE / "research"
OUT.mkdir(exist_ok=True)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(value):
    return f"{value * 100:.4f}%"


results = read(PAYLOAD / "results.json")
protocol = read(PAYLOAD / "protocol.json")
frozen = read(PAYLOAD / "frozen.json")
runtime = read(PAYLOAD / "runtime.json")
receipt = read(HERE / "recovery/recovery_receipt.json")
audit = read(HERE / "postrun_audit/completed_t51_audit.json")
assert audit["status"] == "PASS" and receipt["complete_experiment_verified"]
assert protocol["github_sha"] == receipt["producer_sha"] == audit["producer_commit"]
public_models = {}
for name, conditions in results["models"].items():
    original = conditions["original"]
    public_models[name] = {
        "selected_epoch": frozen["models"][name]["selected_epoch"],
        "minimum_cal_token_nll": frozen["models"][name]["minimum_cal_nll"],
        "training_seconds": frozen["models"][name]["train_seconds"],
        "weights_sha256": frozen["models"][name]["sha256"],
        "conditions": {k: v["summary"] for k, v in conditions.items()},
        "original_by_recording": original["by_episode"],
        "original_teacher_forced_token_counts": {k: v for k, v in original["teacher_forced_tokens"].items() if k != "by_token_id"},
        "executed_integrity_gates": {k: v["executed_integrity_gate"] for k, v in conditions.items() if "executed_integrity_gate" in v},
        "original_generation_ms_per_clip_batch32": original["generation_ms_per_clip_batch32"],
        "lexical_diagnostic_original": audit["lexical_diagnostics_original_only"]["models"][name]["summary"],
    }
state = {
    "stage": "T51 completed; T52 implementation separate and not yet executed",
    "decision": "No promotion: no robust semantic improvement",
    "producer_commit": receipt["producer_sha"], "run_id": receipt["run_id"], "job_id": receipt["job_id"],
    "producer_tree": "9075c79480175628b1cf3c906c4f617e9aa74b01",
    "transport_rescue": {"commit": "55739737240b30fbe55df9d60572ac54dc1cdd81", "run_id": 47036659293,
                         "training_repeated": False, "private_key_sent": False, "shards_verified": 8},
    "cohorts": audit["cohorts"], "models": public_models,
    "baselines": {k: {"summary": v["summary"], "by_recording": v["by_episode"],
                      "max_generation_tokens": v["max_generation_tokens"]} for k, v in results["baselines"].items()},
    "tokenizer": protocol["tokenizer"], "max_generation_tokens": protocol["max_generation_tokens"],
    "runtime": runtime, "private_artifact": {k: receipt[k] for k in ("artifact_name", "artifact_bytes", "artifact_sha256", "payload_manifest_sha256", "payload_files_verified")},
    "log_sha256": receipt["log_sha256"], "log_bytes": receipt["log_utf8_bytes"],
    "independent_audit": {"sha256": sha(HERE / "postrun_audit/completed_t51_audit.json"), "checks": audit["checks_passed"],
                          "reports": audit["generation_reports_audited"], "rows": audit["generation_rows_audited"],
                          "recomputed": ["WER", "CER", "exact", "diversity", "EOS", "saved token decodes"],
                          "producer_only": ["chrF++", "BLEU", "latency", "token rank logits", "tokenizer re-encoding"]},
    "test_used_for_fit_selection_or_geometry": False, "global_annotation_csv_parsed": True,
    "historical_test_blindness_certified": False, "new_signers_certified": False,
    "bert_score_computed": False, "certified_factual_audit": False, "real_camera_measured": False,
    "stable_zip_sha256": "e0ff0ff1412ad8b72e3a3ab911ea6e5fedf8f7633c71b746345470b929bff2e3",
    "historical_rgb_candidate_zip_sha256": "d1f3f63f24da32b8c8a888b5bc7925c372a5ff49c7309fe29ff78b945bab5f04",
    "lsa64_cache_zip_sha256": "27cb2e8033f61816a41f110967808b1418a594516895e60932b0e6bafd7dc3b2",
    "main_or_production_modified": False,
}
(OUT / "T51_STATE.json").write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n")

lines = [
    "# T51: entrenamiento directo completo, resultado y estado verificable", "",
    "**No hubo una mejora semántica robusta y no se promueve ningún modelo.** T51 terminó realmente: seis modelos directos, adquisición completa de 4.150 FIT y 144 CAL, selección por NLL CAL, generación y ocho condiciones por modelo. Se recuperaron los seis pesos y las predicciones privadas. El problema de tokens desconocidos quedó corregido; la fidelidad a la fuente sigue sin resolverse.", "",
    "## Ejecución y selección", "",
    "- [Run T51 47033788492](https://github.com/GatDeguin/repos_train/actions/runs/47033788492), job `144004839744`, éxito.",
    "- [Productor e5b82fc3a8f65728b4c029cc2554be23a82adb0a](https://github.com/GatDeguin/repos_train/commit/e5b82fc3a8f65728b4c029cc2554be23a82adb0a), rama `lsat-t51-direct-full-fit`.",
    "- Protocolo fijado antes de ejecutar: `research/T51_DIRECT_CAL_PROTOCOL.md`; implementación `tools/t51_direct_translation.py`, SHA256 `9b0f510937d48eeafdca15301741bca24e38c6906359a52df5b78892b35d143f`.",
    "- FIT: 4.150 clips de 43 grabaciones. CAL: 144 clips de seis grabaciones disjuntas de FIT. Las identidades de señante no están certificadas. CAL es histórico y se usa para seleccionar; no es un banco ciego.",
    "- Las 4.294 fuentes y sus NPZ derivados coincidieron por hash con los padres T41/T42. Se preservó cada ID previsto. Los arrays temporales del runner no se exportaron: estos recibos no constituyen una caché LSA-T persistente.",
    "- Dos semillas, 511203 y 511204; relaciones, coordenadas raw y máscaras/reloj sin geometría; 216.144 parámetros por red. Misma inicialización y agenda por semilla. Doce épocas, 1.560 actualizaciones por red, batch32, AdamW lr0,002/weight_decay0,004 y clip de gradiente1.",
    "- Cada checkpoint se eligió por mínimo NLL CAL con primer empate. Los seis quedaron congelados antes de generación libre y controles. Las épocas seleccionadas fueron 12/12/12 y 11/12/11, respectivamente.",
    "- Se reinfirieron T42 visual y T42 lenguaje sobre los mismos 144 clips, con su tokenizador y su límite histórico de 90 tokens. T51 usa 123, derivado solo del máximo FIT. Los vocabularios difieren; sus NLL de tokens no son comparables.",
    "- Se descargó y parseó el CSV global de anotaciones, incluidos bytes de todas las particiones. Solo los targets FIT/CAL permitidos entraron al ajuste, selección y métricas. No se adquirieron geometrías DEV/TEST. La reserva de 814 TEST/5 grabaciones estaba versionada antes del entrenamiento; no certifica ceguera absoluta del historial.", "",
    "## Generación original: denominadores comunes", "",
    "**144 clips, 2.049 palabras y 12.115 caracteres de referencia.** WER puede superar100% por inserciones. No se elige retrospectivamente una semilla favorable ni se promueve el resultado con menor WER.", "",
    "| Modelo | Exactas /144 | Ediciones de palabra | WER | CER | chrF++ | BLEU-4 | Salidas distintas | EOS /144 |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for name, entry in [(k, v["original"]) for k, v in results["models"].items()] + list(results["baselines"].items()):
    s = entry["summary"]
    lines.append(f"| {name} | {s['exact']} | {s['word_edits']} | {pct(s['wer'])} | {pct(s['cer'])} | {s['chrfpp']:.5f} | {s['bleu4']:.5f} | {s['distinct_predictions']} | {s['eos']} |")
lines += ["", "Raw511204 reduce31 ediciones frente a T42 visual y13 frente a nuisance de su semilla. La otra semilla raw empeora982 ediciones frente a T42 visual. Relaciones empeora respecto de raw en ambas semillas. Estas comparaciones no sostienen una ganancia robusta: el mayor chrF++ de T51 coexiste con errores graves y fuerte variación entre semillas.", "",
          "## Controles negativos ejecutados", "",
          "WER sobre las mismas referencias, siempre144 clips. El vacío se muestra antes de la puerta de integridad para exponer el comportamiento crudo de la red.", "",
          "| Modelo | Original | Cero geometría | Estático | Desordenado | Desorden geométrico/máscara fija | Invertido | Otra fuente | Vacío crudo |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
order = ("original", "zero", "static", "shuffle", "mask_shuffle", "reverse", "wrong_source", "blank")
for name, entries in results["models"].items():
    lines.append("| " + name + " | " + " | ".join(pct(entries[c]["summary"]["wer"]) for c in order) + " |")
lines += ["", "En relaciones, desordenar o sustituir la fuente mejora WER en ambas semillas. Raw511204 obtiene97,7062% en original,97,5598% estático y97,2182% con otra fuente. Los controles no sostienen fidelidad temporal o correspondencia semántica fiable. Los donors tienen otra referencia y preferentemente la misma grabación; no son contradicciones lingüísticas certificadas.", "",
          "La única coincidencia exacta de la primera semilla visual es el mismo clip en relaciones/raw. En relaciones también permanece exacto con geometría cero, estática y otra fuente; no puede presentarse como evidencia de comprensión visual.", "",
          "La puerta geométrica se ejecutó antes del decoder: original144 emisiones/0 abstenciones en cada red; cero geometría y vacío0 entradas al decoder/144 abstenciones en cada red. Su cobertura original es100% y su exactitud condicional es1/144 o0/144, según la tabla. Evita emitir sin geometría manual observada; no calibra fidelidad semántica.", "",
          "## Predicción de tokens, no Top-k de señas", "",
          "Teacher forcing utiliza el prefijo correcto. El denominador es4.718 tokens subléxicos CAL, incluido EOS. No debe confundirse con traducción libre o clasificación de señas.", "",
          "| Modelo | Top-1 /4718 | Top-3 /4718 | Top-5 /4718 | Macro-F1 de tokens activos |",
          "|---|---:|---:|---:|---:|"]
for name, entries in results["models"].items():
    t = entries["original"]["teacher_forced_tokens"]
    lines.append(f"| {name} | {t['top1']} | {t['top3']} | {t['top5']} | {t['macro_f1_active_tokens']:.6f} |")
lines += ["", "Las métricas por grabación están en `T51_STATE.json`; el detalle por token y por clip está en el artefacto privado. No existen clases de señas ni identidades de señante anotadas para producir aquí una macro-F1 por seña o un desglose por señante.", "",
          "## Tokenizador y diagnóstico textual crítico", "",
          "El BPE1024 nuevo se ajustó solo con FIT, con cobertura1 y byte fallback, sin reglas por palabra. El productor verificó roundtrip exacto en4.150/4.150 FIT y144/144 CAL, con0 UNK. El hash es `26954d6572be6e40737603f5607464243fc85751764705de7659c050ea9538af`. La auditoría independiente reconstruyó los textos desde los IDs generados y no encontró UNK ni bytes UTF-8 inválidos en las hipótesis T51. El fallo de traducción no se explica por el techo del tokenizador que limitó T50.", "",
          "Las reglas de auditoría se fijaron antes de abrir las hipótesis. Los ocho modelos omiten las16 instancias de marcadores explícitos de negación presentes en15 referencias, y ninguno conserva ninguna de las35 menciones exactas escritas con dígitos presentes en21 referencias. Algunos generan otros marcadores o cifras. Son discrepancias léxicas: no se certifica alcance de negación, equivalencia entre palabras y cifras, hechos frente al video, referentes o alucinación semántica general. No se computó BERTScore.", "",
          "## Recursos, auditoría y recuperación", "",
          f"Runtime medido antes de exportar: **{runtime['wall_seconds']:.3f}s** de pared; CPU usuario{runtime['user_cpu_seconds']:.3f}s y sistema{runtime['system_cpu_seconds']:.3f}s; pico RSS{runtime['rss_max_kib_linux']:,}KiB. Cada entrenamiento tomó29,629–34,797s. Linux, Python{runtime['python']}, Torch{runtime['torch']}, NumPy{runtime['numpy']}, tres hilos. La adquisición domina el tiempo total.", "",
          "Generación original amortizada por clip con batch32:0,194–1,379ms. No incluye cámara ni extracción en vivo; no es latencia individual de streaming. El muestreo del clip completo y la media global para inicializar el decoder usan el final del clip. No se anuncia inferencia causal en vivo.", "",
          f"El auditor independiente pasó **{audit['checks_passed']:,} comprobaciones**, sobre50 reportes y7.200 filas. Recalculó WER/CER/exactitud/diversidad/EOS, comparaciones pareadas y decodificación de IDs; verificó hashes, parámetros, agendas y selección. No repitió Torch local ni chrF++/BLEU, que se conservan como mediciones del productor. Los conteos de checks no son muestras estadísticas ni evidencia adicional de generalización.", "",
          f"Auditoría completa SHA256 `{sha(HERE / 'postrun_audit/completed_t51_audit.json')}`. Artefacto privado **{receipt['artifact_bytes']:,}bytes**, SHA256 `{receipt['artifact_sha256']}`, con21 archivos de contenido verificados y seis pesos, tokenizador, recibos y referencias/predicciones privadas. Su escritura persistente fue confirmada; no contiene la clave privada ni arrays del corpus.", "",
          "El conector falló dos veces al leer directamente el log de9.366.364bytes. [T51R run47036659293](https://github.com/GatDeguin/repos_train/actions/runs/47036659293), productor `55739737240b30fbe55df9d60572ac54dc1cdd81`, copió ese log en ocho partes opacas con hashes. Los ocho jobs finalizaron con éxito. Se comprobaron offsets contiguos, SHA de cada parte y SHA global `115e3dbafc4f631d1c66a5feda61f56a915dc383137a5ff461653f722bdc5856`, y se descifraron localmente los2.228 fragmentos del envelope original. No se repitió entrenamiento ni se envió la clave al runner. No se infiere un límite exacto del conector.", "",
          "Todos los runners nuevos fueron estándar en repositorio público; no se solicitaron artifacts/cache nuevos ni servicios de pago. T51R realizó solamente copias del log existente.", "",
          "## Estado acumulado y siguiente hipótesis", "",
          "T50 probó aprendibilidad en64 FIT: cuatro redes visuales63/64, frente a53–54/64 de máscaras/reloj, bajo el techo del tokenizador antiguo. Era memorización, no validación. T51 demuestra que ese resultado no se traslada automáticamente a la generación sobre grabaciones separadas.", "",
          "T50D cerró233/233 fuentes antes fallidas por HTTP429. TRAIN con recibo pasó5.298→5.531; quedan612 FIT sin recibo conocido,510 de ellos de más de20s. No se conservaron esos arrays en T50D. El manifiesto de612 quedó fijado como metadatos, sin presentarlo como reserva nueva.", "",
          "El respaldo LSA64 conserva3.200 secuencias reales y su hash `27cb2e8033f61816a41f110967808b1418a594516895e60932b0e6bafd7dc3b2`. V6.2 y el candidato RGB original se preservan con rollback; no se reevalúan aquí ni se mezclan sus denominadores con traducción. No se modifican main o dependencias de producción.", "",
          "El diagnóstico de muestreo muestra1.446/4.150 FIT y49/144 CAL por debajo de5Hz únicos al fijar48 posiciones. El antecedente T41 physical16 no ganó la medida estricta en la semilla recuperada (35/119 frente a36/119) y costó2,72×. Conservar más frames sigue siendo una hipótesis, no una mejora semántica demostrada.", "",
          "El ataque siguiente cambia el objetivo de aprendizaje: exigir mayor verosimilitud de la referencia con su geometría correcta que con la de otro clip, manteniendo iguales máscaras y reloj. T52 se implementa por separado con CE emparejada y control nuisance idéntico; no hay resultados T52 en este cierre. El protocolo, semillas y peso del contraste se fijan antes de ejecutarlo. TEST sigue fuera de selección. No se promete que esta intervención resuelva traducción fiel.", "",
          "## Reproducción", "",
          "El workflow productor fija Actions y dependencias de investigación. Para auditar sin red, colocar el ZIP privado descifrado, los padres T41/T42 y los metadatos históricos según `t51/postrun_audit/README.md`, y ejecutar `audit_completed_t51.py` con el commit y run anteriores. `t51/recovery/assemble_t51r_logs.py` reconstruye el log; `recover_t51.py` valida el envelope localmente con la clave previamente preservada; `t51/build_closure.py` regenera este informe sin publicar captions. La evidencia auxiliar y las referencias parentales se conservan por separado. Ninguna comprobación aritmética sustituye una evaluación nueva o una cámara física.", ""]
report = "\n".join(lines)
for before, after in {
    "superar100%": "superar 100%", "Raw511204": "Raw 511204", "Raw511203": "Raw 511203",
    "reduce31": "reduce 31", "y13": "y 13", "empeora982": "empeora 982", "obtiene97": "obtiene 97",
    "original144": "original 144", "vacío0": "vacío 0", "decoder/144": "decoder / 144", "es100%": "es 100%",
    "es1/144": "es 1/144", "o0/144": "o 0/144", "es4.718": "es 4.718", "BPE1024": "BPE 1024",
    "cobertura1": "cobertura 1", "en4.150": "en 4.150", "y144": "y 144", "con0": "con 0",
    "las16": "las 16", "en15": "en 15", "las35": "las 35", "en21": "en 21",
    "usuario{": "usuario {", "sistema{": "sistema {", "RSS{": "RSS {", "tomó29": "tomó 29",
    "batch32": "batch 32", "clip con batch 32:0": "clip con batch 32: 0", "sobre50": "sobre 50", "y7.200": "y 7.200",
    "con21": "con 21", "log de9": "log de 9", "run47036659293": "run 47036659293", "los2.228": "los 2.228",
    "en64": "en 64", "visuales63": "visuales 63", "frente a53": "frente a 53", "cerró233": "cerró 233", "pasó5.298": "pasó 5.298",
    "quedan612": "quedan 612", ",510": ", 510", "de20s": "de 20 s", "de612": "de 612", "conserva3.200": "conserva 3.200",
    "muestra1.446": "muestra 1.446", "y49/144": "y 49/144", "de5Hz": "de 5 Hz", "fijar48": "fijar 48",
    "(35/119 frente a36/119)": "(35/119 frente a 36/119)", "costó2,72": "costó 2,72", "lr0,002": "lr 0,002",
    "weight_decay0,004": "weight_decay 0,004", "gradiente1": "gradiente 1", "29,629–34,797s": "29,629–34,797 s",
    "0,194–1,379ms": "0,194–1,379 ms", "2.154.064KiB": "2.154.064 KiB"
}.items():
    report = report.replace(before, after)
(OUT / "T51_RESULTS_AND_STATE.md").write_text(report, encoding="utf-8")
print(json.dumps({p.name: {"sha256": sha(p), "bytes": p.stat().st_size} for p in OUT.iterdir() if p.is_file()}, indent=2))
