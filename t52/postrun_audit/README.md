# Auditor independiente posterior a T52

Este documento corresponde a la **preparación anterior a abrir predicciones T52**. El código y sus pruebas verifican contratos de software; todavía no hay métricas T52 producidas por esta auditoría. El cierre con resultados deberá escribirse en un archivo nuevo y conservar este registro de preparación.

Procedencia esperada:

| Elemento | Identidad |
|---|---|
| Productor | `0362510b6bc07471b1bec4161e3aef3bb889c45d` |
| Árbol | `6c393f555b6c3a1b546879469af0c3abbb06a38e` |
| Rama | `lsat-t52-source-contrast` |
| Workflow | [47039823279](https://github.com/GatDeguin/repos_train/actions/runs/47039823279) |
| Job de entrenamiento | `144025057087`, nombre `T52 research` |
| Fuente principal revisada | `3247ce50f58848f9acd0a2e9a7577da675c37711f7b22ce303fd02b0d1e4b359` |

Los ocho jobs relay pertenecen al mismo workflow y solo copian bytes opacos del log productor. No son entrenamientos adicionales. El payload autentica commit y fuentes, pero no contiene por sí solo el run/job; sus IDs son expectativas del coordinador. Antes de auditar el paquete descifrado, la recuperación debe verificar identidad/éxito del job productor, `T52_TRANSFER` completo, `T52_COMPLETE`, hashes y cierre de los shards, hash del log original, autenticación del envelope y hashes del ZIP. El auditor no consulta GitHub ni certifica esos pasos externos por su cuenta.

## Ejecución

```bash
python /workspace/scratch/a2269b678626/t52/postrun_audit/audit_completed_t52.py /ruta/absoluta/al/artifact \
  --expected-commit 0362510b6bc07471b1bec4161e3aef3bb889c45d \
  --expected-run-id 47039823279 \
  --expected-producer-job-id 144025057087 \
  --output /ruta/fuera/del/artifact/completed_t52_audit.json
```

Los defaults apuntan a los recibos FIT/CAL históricos, el ZIP tokenizer T42 y el artefacto T51 ya recuperados. Se cambian con `--parent-inputs`, `--parent-tokenizer-zip` y `--prior-artifact`. La estructura del workspace conserva `t51/postrun_audit` con los módulos heredados, cuyos SHA se comprueban antes de usarlos. No se editan esos módulos. La salida debe quedar fuera del payload inmutable.

## Verificaciones previstas

- Manifiesto completo y exacto, ausencia de fallo, exportación completa sin caché, fuentes FIT4.150/CAL144 idénticas a los padres y separación de IDs/grabaciones.
- Doce safetensors, 21 tensors F32 y 216.144 parámetros por modelo, offsets/shapes/finitud y concordancia con checkpoint/frozen/manifiesto.
- Semillas, dos objetivos y tres representaciones; doce épocas y 1.560 actualizaciones; inicializaciones declaradas iguales dentro de cada semilla y mínimo NLL CAL con primer empate exacto. No se reejecuta el optimizador.
- Reconstrucción de donantes a partir de hashes de referencias, grabación, duración y longitud del target; ninguna referencia completa FIT se necesita. Reconstrucción de la agenda con las longitudes exportadas, incluido BOS, para verificar la agenda completa.
- Recibos de máscaras, reloj y duración comunes, con nuisance idéntico; son recibos exportados, sin reextracción de coordenadas. Aritmética de ranking condicionado: victorias, empates, derrotas, tolerancia 1e−6 y medio crédito por empate, global y por grabación. Nuisance debe empatar los 144 pares.
- Recomputación de WER, CER, coincidencia exacta, diversidad, EOS, palabras generadas y denominadores desde texto privado. Se esperan **98 reportes, 14.112 filas y 144 clips en cada reporte**: doce modelos por ocho condiciones y dos baselines T42.
- Comparaciones pareadas CE/contraste por semilla y representación; relaciones frente a coordenadas y nuisance; original frente a controles; cada modelo frente a T42. Separación por grabación sin intervalos que pretendan generalización.
- Incertidumbre descriptiva fijada antes de abrir predicciones: diferencia contraste−CE de ediciones de palabra y WER por cada una de las seis grabaciones, rango entre grabaciones y seis cálculos leave-one-recording-out, por semilla y representación. Se retiran los errores/denominadores de una grabación de la suma, sin reentrenar ni reseleccionar. No es validación cruzada, bootstrap, intervalo ni prueba de significación; los 144 clips no se presentan como observaciones independientes.
- Comparación de cada repetición CE con T51 ya abierto, tanto en predicciones como en pesos. Las diferencias se miden; no se presupone identidad bit a bit. La comparación principal de objetivos es la CE reentrenada en el mismo job T52.
- Aritmética de Top-1/3/5 y F1 por token bajo teacher forcing; estos no son Top-k de señas ni de traducción. Gates, cobertura, abstención, precisión condicional y latencia amortizada se verifican como recibos.
- Decodificación independiente de los IDs guardados con los tokenizers exactos, incluido byte fallback. No vuelve a codificar BPE ni ejecuta inferencia.

## Privacidad y diagnóstico textual

El texto privado se lee localmente y la salida conserva solo agregados, IDs de grabaciones y hashes. No imprime referencias, hipótesis, números literales ni valores de pesos. El diagnóstico léxico reutiliza exactamente las reglas fijadas antes de T51: marcadores autónomos `no/nunca/jamás/tampoco` y menciones con dígitos. Se cuentan inserciones/omisiones textuales; no se interpretan alcance de negación, unidades, fechas, equivalencias con números escritos en palabras ni hechos del video.

Las discrepancias léxicas no equivalen a errores semánticos certificados. Referentes, fidelidad factual y alucinación semántica general quedan sin evaluar. Las coincidencias de inventarios vacíos tampoco cuentan como precisión semántica. Estos diagnósticos no seleccionan checkpoints.

## Límites

CAL144 es histórico y selecciona checkpoints. No es un banco ciego, no acredita nuevos señantes y no habilita promoción. No se abre DEV/TEST ni se reextrae fuente alguna. Los hashes de los NPZ derivados se comparan, pero los arrays no forman parte del paquete y no se reinspeccionan. Los tiempos son del productor, de clips completos y batches; no son cámara ni latencia extremo a extremo. chrF++ y BLEU son mediciones del productor, sin una segunda ejecución local de esas librerías. BERTScore y hechos del video no están certificados. La interfaz de ranking ve un target completo bajo teacher forcing y no mide generación libre.

El modelo estable V6.2 y el candidato RGB pertenecen a reconocimiento aislado, con tareas y denominadores diferentes; sus métricas no se mezclan con este experimento de traducción. Ninguna cantidad de checks de integridad demuestra por sí sola mejora semántica.

## Prueba local sin artefacto

```bash
python /workspace/scratch/a2269b678626/t52/postrun_audit/audit_completed_t52.py --self-test
```

Comprueba edición, agregación, pareado por ID, reglas léxicas y decodificación UTF-8 con fixtures. No abre predicciones T52, no ejecuta Torch ni entrena.

El módulo separado añade 26 pruebas sintéticas, ejecutadas con resultado PASS y salida real conservada en `training_selftest.log`:

```bash
cd /workspace/scratch/a2269b678626/t52/postrun_audit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v test_audit_t52_training
```

Cubren planes de donantes, visibilidad, clocks, agendas, historias/denominadores, empates de ranking, pesos finitos, diferencias de un ULP, ceros con signo y errores sanitizados. `main_selftest.json` conserva la salida de la prueba del main. El manifiesto de preparación fija estos archivos antes de leer resultados T52.
