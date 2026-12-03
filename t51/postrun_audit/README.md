# Auditor independiente posterior a T51

Estado de preparación: código listo y selftests sintéticos pasados. Todavía no se ejecutó sobre el artefacto T51 ni se abrieron sus predicciones. No hay métricas T51 producidas por estos auditores en esta etapa.

Run esperado: [47033788492](https://github.com/GatDeguin/repos_train/actions/runs/47033788492). Commit esperado: `e5b82fc3a8f65728b4c029cc2554be23a82adb0a`. El identificador del run es una expectativa provista por el coordinador, no un campo del payload. Su estado y los marcadores de transferencia deben verificarse en GitHub/log por la recuperación antes de usar el archivo descifrado.

## Ejecución cuando el paquete esté descifrado

```bash
python audit_completed_t51.py /ruta/absoluta/al/artifact \
  --expected-commit e5b82fc3a8f65728b4c029cc2554be23a82adb0a \
  --expected-run-id 47033788492 \
  --output /ruta/fuera/del/artifact/completed_t51_audit.json
```

Los defaults de los padres apuntan a los recibos históricos y tokenizer T42 ya recuperados en esta sesión. Se pueden cambiar con `--parent-inputs` y `--parent-tokenizer-zip`. No hay acceso de red ni descarga de corpus. La salida debe quedar fuera del directorio inmutable del payload.

El script principal requiere `export_status=complete`, integridad exacta del manifiesto y ausencia de `failure.json`. El módulo de entrenamiento puede auditar por separado contratos completos dentro de un paquete parcial, pero nunca lo certifica como experimento completo.

## Alcance

- Manifiesto, archivos y hashes, fuentes históricas FIT4150/CAL144, separación de IDs/grabaciones y metadatos de sampling.
- Seis safetensors F32: shapes, offsets, finitud, 216.144 parámetros cada uno, hashes concordantes entre manifest, checkpoint y frozen.
- Doce épocas, 1.560 actualizaciones, mínimo NLL CAL con primer empate exacto, inicializaciones declaradas iguales dentro de cada semilla y agendas completas. Se reconstruyen buckets y posiciones de batches del RNG y se verifican restricciones comunes de orden estable por longitud. Las longitudes FIT privadas no se reconstruyen.
- Recomputación de WER, CER, coincidencia exacta, diversidad, EOS y denominadores desde las predicciones privadas: se esperan 50 reportes y 7.200 filas, siempre 144 clips por reporte.
- Comparaciones pareadas por clip y grabación entre relaciones/coordenadas/control de máscaras-tiempo, y contra T42 visual/lenguaje. Controles destructivos comparados con original por modelo.
- Aritmética de Top-1/3/5 y F1 por token, gates, cobertura, precisión condicional y tiempos amortizados. Los logits y tiempos no se vuelven a medir.
- Decodificación independiente de los IDs guardados usando los tokenizers exactos: identity y byte fallback para T51; tokenizer histórico para T42. Incluye el tratamiento de bytes UTF-8 inválidos de SentencePiece v0.2.1. No vuelve a codificar referencias BPE ni ejecuta la red.

Los hashes de fuentes deben coincidir con el padre. Los hashes del NPZ derivado se comparan y cualquier diferencia se declara; no se confunde serialización idéntica con igualdad numérica de coordenadas. Los arrays no están incluidos en el paquete y no se reabren.

## Diagnóstico textual conservador

Se aplica únicamente a `original` en los seis modelos directos y los dos baselines. Las reglas quedaron escritas antes de abrir las predicciones T51 y no se usan para selección:

- Marcadores autónomos `no`, `nunca`, `jamás`, `tampoco`, con NFC/casefold y límites de palabra.
- Menciones escritas con dígitos, conservando signo y puntuación. No se interpretan valores, unidades, fechas ni equivalencias con palabras numéricas.
- Comparación de multiconjuntos por clip, con conteos de omisiones e inserciones de marcadores, presencia perdida/agregada y coincidencia de inventario. Los casos contienen hashes del clip, referencia, predicción y valores discordantes; no se exporta el texto ni el número literal.

Se trata de **discrepancias textuales**, no de errores semánticos certificados. Una paráfrasis o un formato equivalente puede producir una discrepancia; coincidencia de marcadores tampoco prueba fidelidad. Los casos con inventario vacío en referencia y predicción cuentan como coincidencia textual, nunca como precisión semántica. No se evalúan hechos del video, alcance semántico de negación, referentes, omisiones semánticas o alucinación general.

## Límites

CAL es histórico y se usó para elegir checkpoints. No hay banco ciego ni intervalos de generalización. Las grabaciones no certifican señantes distintos. chrF++ y BLEU quedan como mediciones del productor, sin recomputación local. La precisión del gate con cobertura parcial carece de IDs/outputs aceptados exportados; se verifica la aritmética y se conserva como recibo del productor. EOS y predicciones son recibos guardados, no una nueva inferencia.

La capacidad de recopilar y auditar este paquete no implica mejor traducción ni habilita promoción de V6.2. Los tiempos son de clips completos y batches, sin cámara real. Las métricas LSA64 no comparten tarea ni denominador.

## Selftests de preparación

```bash
python audit_completed_t51.py --self-test
python audit_training_contract.py --selftest
```

El primero comprueba edición y agregación ponderada, pareado por ID, marcadores léxicos y UTF-8 con fixtures sintéticos. El segundo pasó diez casos sintéticos, incluidos pesos no finitos, shapes incorrectos, selección del empate equivocado y agendas alteradas. Se verificó además el contrato del tokenizer T42 histórico sin abrir predicciones T51. Estos son tests de software; no resultados de reconocimiento o traducción.
