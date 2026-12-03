# Antecedente T41: conservar más frames no demostró mejor semántica

**El artefacto T41 preservado no justifica presentar 16 Hz como una mejora demostrada ni elegirlo automáticamente como siguiente ataque.** En su semilla 411204, physical16 conservó más frames y consumió más cómputo, pero obtuvo **35/119** pares estrictos frente a **36/119** de fixed48. Una nueva prueba en el decoder directo solo tendría sentido como hipótesis distinta, condicionada a los resultados T51.

## Alcance exacto de esta revisión

Se leyó el [artefacto del run 47000420051](https://github.com/GatDeguin/repos_train/actions/runs/47000420051), ID 15672840192, ya recuperado y preservado. Este ZIP contiene **solo la semilla 411204**. No se extrapola a semillas cuyos resultados no están en ese archivo.

Se verificaron 17 entradas JSON contra el manifiesto del ZIP y se extrajeron únicamente sus agregados. No se abrieron pesos, poses, referencias lingüísticas ni arrays TEST; no hubo inferencia o entrenamiento nuevo. El script `review_t41_aggregates.py` reproduce la extracción y `T41_CADENCE_AGGREGATES.json` conserva protocolo, agregados, denominadores y hashes.

T41 utilizó 4.150 FIT, 144 CAL y 238 clips DEV agrupados en 119 pares de siete grabaciones históricas. Comparó presencia/asociación débil de palabras de captions mediante un encoder inicializado en los pesos T34. Seleccionó por BCE de CAL durante seis épocas; no produjo traducción libre ni puntuó orden de una frase generada. Ambos brazos visuales de esta semilla eligieron la época 4 y compartieron agenda de ejemplos/actualizaciones.

## Qué ganó y qué perdió physical16

| Agregado DEV histórico | fixed48 visual | physical16 visual |
|---|---:|---:|
| Pares estrictos | **36/119** | 35/119 |
| Macro de estrictos entre grabaciones | **30,14 %** | 29,17 % |
| Pares asignados | 79/119 | **83/119** |
| Pares con mayoría léxica en ambos miembros | **39/119** | 38/119 |
| Aciertos de contenido en primera posición | **35/238** | 32/238 |
| Aciertos de contenido en cinco posiciones | 126/1.190 | **128/1.190** |
| Tiempo de ajuste del brazo visual | **201,181 s** | 547,934 s |
| Frames procesados durante el ajuste | 1.788.480 | 5.079.537 |

La pérdida estricta fue un par, **−0,84 puntos porcentuales**; la macro cayó **−0,97 puntos**. Hubo tres grabaciones con mejora, dos con regresión y dos empatadas. El intervalo descriptivo del bootstrap por grabación guardado en el artefacto fue **[−11,17; +8,12] puntos**. Su ancho y el DEV reutilizado impiden convertirlo en una confirmación estadística nueva.

En el conjunto FIT/CAL/DEV, la fracción de frames nativos únicos conservados pasó de **19,40 % a 53,76 %**. El coste visual de entrenamiento fue **2,72 veces mayor**, con **2,84 veces más frames procesados**. Esa ganancia de cobertura temporal es real; no produjo una ventaja en la métrica estricta de esta semilla.

Los aciertos de contenido en cinco posiciones son conteos de palabras presentes en captions sobre 1.190 posiciones, no Top-5 de clases de señas ni BLEU/chrF. Los aciertos generales de primera posición fueron 112 frente a 115; un prior de frecuencia obtuvo 127. Esta tarea permite buenos conteos de palabras frecuentes sin demostrar traducción fiel.

## Controles que impiden una conclusión favorable simple

| Pares estrictos, denominador 119 | fixed48 | physical16 |
|---|---:|---:|
| Original visual | 36 | 35 |
| Invertido | 29 | **40** |
| Desordenado | 24 | 22 |
| Estático | 21 | 19 |
| Geometría cero, mismo modelo | 3 | 0 |
| Nuisance entrenado sin geometría | 28 | 17 |

La separación entre visual y nuisance aumenta de 8 a 18 pares, pero se explica principalmente por la caída del nuisance de 28 a 17: el visual también cae, de 36 a 35. **Una mayor ventaja frente a un control más débil no equivale a mejora visual absoluta.**

El invertido physical16 supera al original en cinco pares. Esto no respalda una interpretación de orden temporal semántico correcto. Además, el objetivo de presencia de palabras de T41 no evalúa por sí mismo el orden de una oración; no corresponde convertir estos controles en una evaluación de traducción que no se hizo.

## Qué podría justificar una prueba diferente con el decoder T51

El diagnóstico de muestreo T51, separado de sus resultados, identifica **1.446/4.150 FIT y 49/144 CAL por debajo de 5 Hz únicos** al comprimir a 48 posiciones. Reproduce 25.764 comprobaciones de metadatos y no carga poses, targets o TEST. Ese dato demuestra pérdida de resolución temporal; no demuestra daño semántico ni que 16 Hz lo repare.

T51 ofrece un objetivo distinto: generación de una secuencia de texto ordenada desde inicialización aleatoria, con tokenizer FIT y comparación de generación real. Ese cambio permite formular una pregunta nueva sobre la información temporal que utiliza el decoder. La decisión debe esperar sus resultados. Si el fallo principal resulta ser otro —por ejemplo, predominio del modelo de lenguaje o incapacidad de aprender el objetivo—, cambiar cadencia no queda establecido como la intervención de mayor valor.

Una prueba justificable mantendría cohorte, tokenizer, semillas, inicialización, arquitectura y agenda emparejadas; variaría la representación temporal, con longitud variable, cadencia física y máscara de tiempo válida explícita. Debería comparar generación visual absoluta contra la referencia fixed48 y contra nuisance igualmente emparejado, reportar recursos y mantener los controles. Una ganancia de NLL de selección o una mayor separación causada solo por el empeoramiento de nuisance no sería suficiente. Tampoco estos datos históricos permitirían promover una versión como generalización robusta a nuevos señantes.

Los resultados DEV de T41 sirven aquí para limitar una afirmación y evitar repetir un descarte. No se usarán como banco de ajuste de la nueva prueba. **No se implementó T52, no se decidió un lanzamiento y no se repitió adquisición.** El siguiente ataque queda condicionado al cierre T51.

## Hashes verificables

| Fuente o resultado | SHA256 |
|---|---|
| ZIP T41 preservado | `e525d1906dc0d27877e189661e44a0cb592a84194ea8424b8abaff6cfb28fc05` |
| summary.json original | `e3002d84f2dc762cd35d588cdfcfbd7f258f5400afc8e5fb04526ad1247f6c12` |
| comparison.json original | `2f6ca6cb0014bd78499073f4ca393c43e47f57e0b7966cf782721f5b82b074b0` |
| protocol.json original | `c60d3460165384e653a0f3bb4f0babab2e9c965db5f712f5ca5d4dc7dbdfbdd9` |
| Agregados de esta revisión | `077c7559c7540238db7c7d90734f2cff0df7e735a4665f7d3baca4159bd80cb6` |
| Diagnóstico de muestreo T51 | `2679c805c0ddc6157658c1a0d2bf9ec9384208d2cf2b7656791ed0a130b1211c` |
