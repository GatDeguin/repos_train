# T51 — revisión independiente de privacidad, transporte y tokenizer

## Resultado y alcance

**No se encontró un bloqueo material de privacidad en la ruta normal ni en la nueva ruta controlada de fallos del código inspeccionado.** Esta conclusión es una revisión estática de un snapshot; no certifica un run, el tamaño del ZIP real, los logs finales de GitHub Actions ni todos los posibles mensajes internos de bibliotecas nativas. El snapshot final, cuyo main tiene SHA-256 `9b0f510937d48eeafdca15301741bca24e38c6906359a52df5b78892b35d143f`, incluye `export_private`/`entrypoint`, `cryptography==50.0.0`, Actions por SHA y las nuevas declaraciones de anotaciones/procedencia.

Se revisaron `tools/t51_direct_translation.py`, `tools/t51_private_envelope.py`, el envelope histórico T50, el uso de `t50_fit_probe.py`, `.github/workflows/t51-direct.yml`, los contratos de `tests/test_t51_export.py` y `t51/implementation_manifest.json`. Para seguir los puntos de impresión heredados se leyeron las copias locales de `t41_temporal_resolution.py`, `t41_temporal_downloads.py`, `t42_reference.py`, `t30_lsat_semantic.py`, `train_data.py` y `lsat_pose_bridge.py` en `t50/active_t49/source/tools/`. Estos últimos archivos deben vincularse al commit efectivo del lanzamiento; esta revisión no demuestra que una copia remota futura sea idéntica.

No se lanzó entrenamiento, workflow ni descarga; no se leyó corpus, modelo entrenado ni clave privada; no se modificó código. Solo se creó este informe. La evidencia sintética del envelope citada más abajo fue producida previamente por el auditor principal y se leyó, sin repetirla.

## Privacidad de stdout y archivos

- Los `emit` de T51 publican protocolo, configuración, conteos, métricas agregadas y hashes. Las salidas de generación se guardan en `private_predictions.json`; `T51_CAL` y `T51_BASELINE` reciben únicamente `result["summary"]`, cuyo constructor T50 contiene agregados numéricos y texto fijo, sin hipótesis ni referencias. Referencias: `t51_direct_translation.main` y `t50_fit_probe.metrics`.
- El tokenizer completo, los seis modelos, las predicciones y referencias por ID se guardan en `audit_t51`, se incorporan al ZIP en memoria y pasan a `envelope.pack` antes de emitir cualquier chunk. Los arrays nativos se guardan en `_t51_private_cache`, fuera del directorio archivado. Referencias: `t51_direct_translation.main` y `export_private`.
- Las excepciones explícitas del roundtrip contienen etapa e ID, sin el caption. La prueba de igualdad aborta el experimento; no descarta el caption que falló. En la ejecución productiva nueva, `entrypoint` evita publicar incluso el mensaje de esas excepciones: emite solo su clase, fase y hash. Referencias: `t51_direct_translation.roundtrip`, `failure_record` y `entrypoint`.
- La adquisición heredada imprime conteos de admitidos, tiempo y cooldown/status HTTP. Sus errores por muestra se guardan en el recibo privado; si falta alguna muestra, el error superior es genérico. Esto se comprobó por lectura de `t41_temporal_resolution.acquire_one/acquire` y `t41_temporal_downloads._defer` en la copia local indicada arriba.
- El workflow no usa `upload-artifact`, `actions/cache`, `set -x`, volcado del entorno ni impresión de archivos privados. Sí descarga los artifacts históricos como entradas. El job tiene permisos `contents: read` y `actions: read`; no hay lectura de claves privadas en el comando de entrenamiento.
- `minloglevel=2` reduce los logs del trainer SentencePiece. El nuevo handler suprime el traceback y mensaje de las `Exception` ordinarias que llegan desde `main` o desde el exportador. No captura mensajes que una biblioteca ya haya escrito directamente en stdout/stderr ni una terminación nativa; no se ha verificado exhaustivamente ese comportamiento. No se observó una ruta de fuga concreta en los errores propios inspeccionados; la revisión no debe describirse como garantía de ausencia de plaintext ante todo fallo posible.

### Nueva ruta de fallo controlado

`failure_record` utiliza solo `phase`, nombre de clase, SHA-256 de `repr(exc)` y flags fijos; no incorpora el texto de la excepción en stdout ni en `failure.json`. Si `main` falla con `Exception`, `entrypoint` guarda ese registro, intenta una sola exportación cifrada con estado `partial_failure` y termina con código 1. Si esa exportación falla, publica otro registro saneado y no intenta una segunda envoltura ni un fallback plaintext. Si el experimento termina pero falla su exportación final, también termina con código 1, sin `T51_COMPLETE`. Referencias: `t51_direct_translation.failure_record`, `export_private` y `entrypoint`.

Un export parcial correcto sí lleva el marcador **`T47_ENVELOPE_COMPLETE`**, porque ese marcador cierra el transporte cifrado. No significa que el experimento esté completo: `export_status.json` y `T51_TRANSFER` dicen `partial_failure`, no se emite **`T51_COMPLETE`**, y el proceso retorna 1. Los consumidores deben distinguir esos marcadores. El flujo contiene como máximo una llamada a `export_private` por ejecución de `entrypoint`; una emisión interrumpida no dispara reemisión.

La opción separada `--smoke` no pasa por `entrypoint`, pero usa fixtures sintéticos y no carga captions del corpus. Los imports también anteceden al handler; la protección nueva es la ruta productiva de `main`, no un sandbox general para cualquier proceso o import.

Se leyó el test sintético `tests/test_t51_export.py`: extrae las funciones reales por AST, comprueba que un mensaje privado sintético no sale al log, que el cache queda fuera del ZIP, que se preserva la evidencia parcial y que un error de exportación no reintenta ni anuncia `T51_COMPLETE`. Su envelope es un stub de registro; no debe presentarse como prueba criptográfica ni como prueba de todos los errores de terceros. No se ejecutó ese test durante esta revisión; el manifest del implementador informa 9 tests locales, y el auditor principal realiza la comprobación independiente.

## Transporte cifrado y tamaño

El `pack` heredado exige el SHA-256 público esperado y una clave RSA de 3072 bits. Genera una clave AES-256 y nonce aleatorios, cifra el ZIP con AES-GCM y envuelve la clave con RSA-OAEP-SHA256. Los logs contienen ciphertext base64, nonce, clave envuelta, tamaños, hashes y el fingerprint público; no contienen la clave AES ni una clave privada. El parser exige una sola envoltura, índices consecutivos y un marcador final consistente. El desencriptador, que no se invoca desde el entrenamiento, comprueba ciphertext, nonce/AAD, destinatario y plaintext.

El wrapper T51 establece el límite de la instancia importada del envelope en **16.000.000 bytes** y conserva el archivo T50 histórico intacto. El hash del archivo T50 coincide con la evidencia sintética existente. La comprobación de `pack` precede a `emit_envelope`, por lo que un ZIP demasiado grande provoca error antes de emitir el envelope. La estimación preliminar basada en parámetros en `t51_direct_translation.main` no sustituye esa comprobación final. El mismo guard se aplica a un export parcial.

La evidencia previa `envelope_prelaunch.json` informa:

| Caso sintético | Resultado leído |
| --- | --- |
| Payload de 101 bytes | 1.477 bytes de envelope emitido; parse roundtrip correcto |
| Payload de 11.000.000 bytes | 14.820.867 bytes de envelope emitido; 3.581 chunks; parse roundtrip correcto |
| Payload de 12.000.000 bytes | Rechazado por exceder el presupuesto declarado |

**Límite de alcance:** el cálculo en `t50_private_envelope.py:50–56` mide el framing emitido por Python. No cuenta prefijos/timestamps añadidos por Actions ni el resto de líneas del job. Si “16 MB” se interpreta como tamaño del log descargado completo, el código actual no demuestra ese requisito. El ZIP real aún debe superar el guard y el log final debe comprobarse después del run. Tampoco hubo prueba de desencriptado en esta revisión ni en el fixture citado.

## Tokenizer y preservación de captions

El entrenamiento productivo llama exactamente a `train_tokenizer(fit_refs)`; CAL no aparece en ese argumento. La configuración declara BPE de 1.024 piezas, `character_coverage=1.0`, `byte_fallback=True`, `normalization_rule_name="identity"`, un solo thread y orden no mezclado. El modelo se escribe y se calcula su hash antes del roundtrip CAL; después se verifica que el archivo conserva ese hash. Referencias: `t51_direct_translation.train_tokenizer` y el bloque de tokenizer de `main`.

El roundtrip recorre todos los IDs FIT y CAL y exige que `decode(encode(text)) == text` y que no aparezca UNK. Un fallo aborta la cohorte completa. Las referencias evaluadas son las captions tras `base.clean`: casefold, NFC y espacios normalizados. La garantía no es igualdad con los bytes originales sin normalizar. `selection.json` congela todos los IDs antes de tokenizar; la comprobación `set(rows) == wanted` impide que `eligible` suprima silenciosamente un ID congelado. No existe filtro por score, acierto de roundtrip ni resultado del modelo.

Los targets se construyen completos con BOS y EOS y solo se rellenan hasta el máximo del batch. Se preservan todos los targets del FIT congelado. El límite interno de SentencePiece para una oración de entrenamiento es 65.536; esta revisión estática no inspeccionó las longitudes reales del corpus ni afirma que no se active ningún límite interno de la biblioteca. El ajuste es FIT-only por código; el éxito efectivo de los 4.150 + 144 roundtrips requiere la evidencia del run.

### Acceso a anotaciones: declaración corregida

El código descarga y parsea el CSV global fijado por hash. `train_data.read_t(raw)` construye todas las filas antes de que `main` seleccione `wanted`; por tanto, no sería correcto afirmar que los bytes o textos de otras filas jamás se leen en memoria. El snapshot final corrige expresamente la cabecera y añade `annotation_access.complete_pinned_annotation_file_downloaded_and_parsed=True`. La afirmación actual es más acotada: solo los targets FIT/CAL whitelisted se usan en fitting, selección, predicción o evaluación. El flujo inspeccionado respalda esa distinción. Se resolvió la declaración excesiva; no se introdujo un lector que evite parsear las demás filas.

## Reproducción: mejoras finales y límites pendientes

1. **Actions y procedencia: corregidos.** El workflow final fija checkout, setup-python y download-artifact a SHA completos. El protocolo registra `GITHUB_SHA` y hashes del main, features y wrapper T51; mantiene además el hash completo de T50 y los hashes de padres, selección, schedule y tokenizer. El runtime repite commit/hashes e incorpora versiones efectivamente resueltas de safetensors, SentencePiece, pose-format, cryptography y packaging, además de Python, plataforma, Torch, NumPy y SacreBLEU. Estas adiciones permiten atribuir el resultado al código y entorno efectivos del run. Referencias: `.github/workflows/t51-direct.yml` y los bloques `protocol`/`runtime.json` de `main`.
2. **El entorno sigue sin ser una imagen totalmente inmutable.** Python se solicita como `3.13`, `packaging` no tiene versión y las dependencias transitivas no están fijadas con hashes. Las versiones resueltas quedan registradas en un run completo. Cryptography quedó fijado a **`50.0.0`**. Esta revisión no ejecutó la instalación ni comprobó remotamente el origen de los SHA de Actions; el workflow los documenta como observados en el run T50.
3. **La evidencia es anterior al run real.** No se certifican duración, adquisición completa, éxito de los roundtrips reales, tamaño final del ZIP, integridad final del log ni ausencia de uploads en otras configuraciones del repositorio no incluidas en el snapshot revisado.

Estos puntos delimitan reproducción y certificación. No constituyen por sí solos evidencia de filtración de captions o de uso de CAL para ajustar el tokenizer.

## SHA-256 del snapshot inspeccionado

| Archivo | SHA-256 |
| --- | --- |
| `tools/t51_direct_translation.py` | `9b0f510937d48eeafdca15301741bca24e38c6906359a52df5b78892b35d143f` |
| `tools/t51_features.py` | `2787be1a790ad6708b0a2b9f7959120fd201af330feaa093b36940fe273790d7` |
| `tools/t51_private_envelope.py` | `fe5ad2809c8f85cf781571d20b06fb8caf0bc03bc970858e6d3ba3c65892ffdb` |
| `tools/t50_private_envelope.py` | `b28f5b8d4b327a8dd2d8a5606011ecc0d2d9d57f462bec561a93dfd4a0addb3c` |
| `tools/t50_fit_probe.py` | `6a8a193ad7ad1cbc7ab976c0c7679f5892c7c779b3aad426ce0c27db61dc3f35` |
| `.github/workflows/t51-direct.yml` | `b6515fb55ea511439e9ec61836781525ed6290fb677f24398e334b0d894ff568` |
| `tests/test_t51_export.py` | `eff6cc27ad87553fc6df82e00292eacbd8e2f58335151a11f834a63efddae991` |
| `t51/implementation_manifest.json` | `24d428716c9723cf007cf8f8be93069f940d79a2ac29e1d724bdf7442b03c411` |
| `review/envelope_prelaunch.json` | `3ee9f9387c4ecc0b732c60f25445d608c794ec7c47f2bcf07e97f5ef9ae05278` |

Si alguno de estos archivos cambia, las conclusiones deben cotejarse con el diff antes de atribuirlas al nuevo snapshot.
