# T51: auditoría de cierre

## Conclusión

**T51 no demuestra una mejora semántica robusta y no justifica promover una versión.** El entrenamiento y la transferencia terminaron correctamente; la auditoría verificó sus resultados. Las relaciones visuales empeoran WER frente a coordenadas en ambas semillas, y sustituir o desordenar la fuente mejora WER de los modelos de relaciones. La mayor diversidad y el aumento de chrF++ frente al débil baseline T42 no bastan para establecer fidelidad.

La evidencia permite cerrar esta hipótesis con un resultado medido, preservando los pesos y el protocolo. El problema restante ya no es la representabilidad literal que limitaba T50: el tokenizer nuevo superó el roundtrip de todas las referencias FIT y CAL según el productor, y ninguna de las 7.200 generaciones guardadas contiene UNK o bytes inválidos.

## Procedencia y comprobaciones

- [Run original 47033788492](https://github.com/GatDeguin/repos_train/actions/runs/47033788492), estado `completed/success` consultado independientemente por API; commit `e5b82fc3a8f65728b4c029cc2554be23a82adb0a`.
- El rescate T51R transportó el log original en ocho fragmentos. Es recuperación de bytes, sin un segundo entrenamiento. La lectura directa del log grande falló; no se deduce de ello un límite exacto del servicio.
- ZIP privado verificado localmente: **6.843.435 bytes**, SHA-256 `c83e81639fe51773481d1853aad234131d5f1d4a44c245f6423d6eb22ee842be`.
- **21 archivos de payload** y manifiesto íntegros; **145.081 comprobaciones principales + 7.742 del contrato de entrenamiento** pasaron. Estas son comprobaciones de software/evidencia, no observaciones independientes de rendimiento.
- Se recomputaron **50 reportes y 7.200 filas** desde predicciones privadas, y se decodificaron independientemente sus 7.200 secuencias de IDs. Los textos no se incluyen en este informe.
- Los seis modelos conservan 216.144 parámetros, todos finitos. Los hashes concuerdan entre pesos, checkpoint, frozen y manifiesto. Las agendas y mínimos de CAL son consistentes; no se volvió a ejecutar entrenamiento ni inferencia.

## Datos y selección

FIT contiene 4.150 clips de 43 grabaciones, con 132.973 tokens target incluyendo EOS. CAL contiene 144 clips de seis grabaciones, con 4.718 tokens target. FIT y CAL no comparten IDs ni grabaciones. CAL es histórico y se usó para elegir checkpoints; no constituye test ciego y no certifica señantes distintos.

Los recibos FIT y CAL nuevos coinciden byte por byte con sus padres T41 y T42, incluidos los hashes del cache derivado. Trece clips FIT tienen menos de 48 frames nativos; sus 43 intervalos repetidos se representan sin velocidad observada. No hubo adquisición de geometría DEV/TEST. El archivo global de anotaciones se descargó y parseó, y solo la whitelist FIT/CAL se usó para ajuste, selección o evaluación.

Cada modelo recibió 12 épocas y 1.560 actualizaciones. Se seleccionaron las épocas: 511203_relation=12, 511203_raw=12, 511203_nuisance=12, 511204_relation=11, 511204_raw=12, 511204_nuisance=11. Todos los checkpoints se fijaron antes de generación libre y controles.

## Generación original en CAL

Cada fila usa exactamente **144 clips, 2.049 palabras y 12.115 caracteres de referencia**. WER y CER pueden superar 100% porque cuentan inserciones. WER, CER, exactitud, diversidad y EOS fueron recalculados desde los textos guardados; chrF++ y BLEU-4 se conservan como mediciones del productor con sacrebleu 2.5.1.

| Modelo | Exactas | WER % | CER % | chrF++ | BLEU-4 | Distintas | EOS /144 | Palabras generadas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 511203_relation | 1/144 | 177.4524 | 135.2291 | 6.4069 | 0.6634 | 60 | 118 | 2613 |
| 511203_raw | 1/144 | 147.1449 | 115.5840 | 6.6884 | 0.8486 | 51 | 126 | 1967 |
| 511203_nuisance | 0/144 | 518.1064 | 485.6624 | 5.7200 | 0.0542 | 11 | 16 | 10518 |
| 511204_relation | 0/144 | 122.9380 | 104.7544 | 9.1066 | 0.5441 | 47 | 138 | 1451 |
| 511204_raw | 0/144 | 97.7062 | 83.1861 | 8.5948 | 0.1695 | 49 | 144 | 783 |
| 511204_nuisance | 0/144 | 98.3407 | 83.8960 | 6.6263 | 0.0609 | 8 | 144 | 729 |
| t42_visual | 0/144 | 99.2191 | 93.0087 | 2.0494 | 0.0000 | 2 | 124 | 288 |
| t42_language | 0/144 | 99.8536 | 91.9521 | 2.2369 | 0.0000 | 1 | 144 | 288 |

La única coincidencia exacta de `relation` y `raw` en la semilla 511203 es el mismo clip. Ambos modelos también aciertan ese clip con geometría cero y estática; `relation` lo conserva además con fuente incorrecta. Ese acierto aislado no acredita comprensión visual de la frase.

En la semilla 511204, `raw` produce 783 palabras frente a 2.049 de referencia (5,44 frente a 14,23 por clip). Sus 31 ediciones menos que T42 visual y 13 menos que el control nuisance son mejoras pequeñas de distancia textual en ese caso concreto, sin coincidencias exactas. La otra semilla regresa fuertemente. No se eligió un modelo a partir de esta comparación.

## Comparaciones pareadas

- Relaciones frente a coordenadas: **621 y 517 errores de palabra adicionales**, equivalentes a **+30,31 y +25,23 puntos de WER**. Las relaciones empeoran en cuatro de seis grabaciones en la primera semilla y en cinco de seis en la segunda.
- Relaciones frente a nuisance: mejoran en las seis grabaciones de la primera semilla, pero empeoran en las seis de la segunda. Nuisance 511203 genera 10.518 palabras y no termina con EOS en 128/144 clips; esa desventaja extrema se debe considerar junto con su inestabilidad de generación, sin convertirla en prueba semántica a favor del modelo visual.
- `raw` 511204 frente a T42 visual: cuatro grabaciones mejoran WER y dos empatan; sin regresión por grabación en ese comparador concreto. Eso no se reproduce en la otra semilla ni aporta una ventaja sólida sobre nuisance o los controles visuales.
- No se calcularon intervalos de generalización sobre este CAL usado para selección. El detalle por clip/grabación y los pareados está conservado en `completed_t51_audit.json`.

## Controles negativos: WER porcentual de la red sin gate

| Modelo | Original | Geometría cero | Estático | Desordenado | Coordenadas desordenadas / máscara propia | Invertido | Fuente incorrecta | Vacío |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 511203_relation | 177.45 | 266.08 | 211.08 | 139.78 | 149.19 | 149.29 | 169.35 | 98.19 |
| 511203_raw | 147.14 | 119.81 | 153.29 | 121.47 | 108.15 | 111.03 | 147.39 | 120.74 |
| 511203_nuisance | 518.11 | 518.11 | 518.11 | 537.53 | 518.11 | 524.30 | 518.11 | 98.39 |
| 511204_relation | 122.94 | 107.08 | 142.90 | 110.44 | 110.79 | 139.04 | 110.88 | 99.95 |
| 511204_raw | 97.71 | 101.61 | 97.56 | 104.25 | 103.07 | 101.02 | 97.22 | 297.76 |
| 511204_nuisance | 98.34 | 98.34 | 98.34 | 98.73 | 98.34 | 99.32 | 98.34 | 99.41 |

Con fuente incorrecta, WER de relaciones mejora de **177,45% a 169,35%** y de **122,94% a 110,88%**. Cambian 131 y 120 predicciones, respectivamente: hay sensibilidad a la entrada, pero no ventaja de fidelidad textual para la fuente verdadera. Desordenado y coordenadas desordenadas con máscara propia también mejoran WER de relaciones en ambas semillas.

En `raw` 511204, el estático obtiene **97,56% WER** y la fuente incorrecta **97,22%**, frente a **97,71%** original. El estático también obtiene chrF++ 10,5319 frente a 8,5948 original. Esto impide atribuir el pequeño avance frente a T42 a un aprendizaje temporal fiable.

Se verificó invariancia exacta de las predicciones de nuisance entre original, geometría cero, estático, coordenadas desordenadas con máscara propia y fuente incorrecta. Los controles desordenado e invertido también cambian la secuencia de máscaras; su efecto en nuisance no es evidencia de geometría.

Los donantes de fuente incorrecta tienen referencias normalizadas diferentes, pero no son pares semánticos certificados. Mezclar sus coordenadas con máscaras/tiempos propios es un contrafactual artificial.

## Gate y abstenciones

Los seis modelos admiten **144/144 originales**, con cero abstenciones. La precisión literal condicional es **1/144 = 0,6944%** para relaciones y coordenadas de la primera semilla, y cero para los otros cuatro modelos. El gate no está calibrado para abstenerse cuando la traducción es incorrecta.

Para geometría cero y vacío, los seis modelos registran **144 abstenciones, cero emisiones y cero entradas al decoder**. La tabla anterior muestra la auditoría de la red sin filtro; no son emisiones del producto cuando el gate está aplicado. Esta protección comprueba integridad geométrica, sin certificar significado.

## Tokens con teacher forcing

El denominador es **4.718 tokens target, incluyendo EOS**. Se verificó la aritmética y el mínimo NLL del checkpoint; los logits no se recalcularon. Estas Top-k y F1 son de subpalabras bajo teacher forcing, no de señas ni de traducción libre.

| Modelo | Top-1 % | Top-3 % | Top-5 % | Macro-F1 tokens activos | NLL CAL |
|---|---:|---:|---:|---:|---:|
| 511203_relation | 21.0682 | 34.3578 | 41.7338 | 0.127364 | 4.044521 |
| 511203_raw | 20.6231 | 34.6757 | 41.5642 | 0.125746 | 4.057025 |
| 511203_nuisance | 19.8177 | 33.8703 | 40.9284 | 0.119424 | 4.064315 |
| 511204_relation | 20.6019 | 34.1882 | 41.2675 | 0.120633 | 4.078011 |
| 511204_raw | 20.0297 | 34.0822 | 41.0343 | 0.124856 | 4.082791 |
| 511204_nuisance | 20.1145 | 33.6795 | 40.5892 | 0.126444 | 4.091335 |

La reducción de NLL de relaciones respecto a coordenadas es aproximadamente 0,01250 y 0,00478. No se transforma en mejor generación libre. No se comparan NLL entre el tokenizer nuevo y el de T42.

## Diagnóstico textual de negación y números

Las reglas se fijaron antes de abrir las predicciones: marcadores autónomos `no`, `nunca`, `jamás`, `tampoco`, y menciones numéricas escritas con dígitos. El análisis usa multiconjuntos exactos por clip; no interpreta alcance de negación, formatos equivalentes, números escritos con palabras, unidades o referentes.

Las referencias contienen **16 marcadores explícitos en 15 clips** y **35 menciones numéricas en 21 clips**. Los ocho modelos omiten todos esos marcadores exactos según la regla: en los 15 clips de referencia positiva no producen ninguno de los cuatro marcadores. Ninguna de las 35 menciones numéricas exactas se conserva. Esto señala pérdidas de patrones textuales; no equivale a certificar todos esos casos como errores semánticos del video.

| Modelo | Marcadores negación omitidos / insertados | Menciones numéricas omitidas / insertadas |
|---|---:|---:|
| 511203_nuisance | 16 / 0 | 35 / 1 |
| 511203_raw | 16 / 2 | 35 / 148 |
| 511203_relation | 16 / 1 | 35 / 115 |
| 511204_nuisance | 16 / 0 | 35 / 1 |
| 511204_raw | 16 / 1 | 35 / 21 |
| 511204_relation | 16 / 23 | 35 / 16 |
| t42_language | 16 / 0 | 35 / 0 |
| t42_visual | 16 / 0 | 35 / 20 |

Los casos se guardaron mediante hashes del clip, referencia, hipótesis y valores discordantes. No se exponen textos ni números literales. Una inserción de patrón no se llama alucinación semántica; una omisión de patrón no prueba por sí sola pérdida del hecho. La fidelidad factual visual, los referentes y la alucinación general permanecen **no evaluados**. BERTScore tampoco se calculó.

## Tokenizer, recursos y alcance

Tokenizer nuevo SHA-256 `26954d6572be6e40737603f5607464243fc85751764705de7659c050ea9538af`: 1024 piezas, con 256 de byte fallback y 764 normales; normalizador identity y cobertura 1.0. El productor registró roundtrip exacto en 4.150/4.150 FIT y 144/144 CAL sin reentrenar sobre CAL. Se verificaron esos recibos y la decodificación de todas las generaciones. No se volvió a codificar FIT/CAL localmente.

Límite de generación T51: 123 tokens, derivado de FIT; T42 conserva 90. La red T51 no generó UNK ni bytepieces en ninguna de sus salidas auditadas. Por tanto no hay evidencia de que el fallo observado sea el antiguo floor de UNK de T50.

El productor midió **959,8043 s** antes de la exportación, **2.154.064 KiB de RSS máximo** (~2.103,58 MiB), tres threads CPU y 197,8070 s sumando las seis llamadas de entrenamiento/validación/recarga. Runtime: Python 3.13.18, PyTorch 2.10.0+cpu, NumPy 2.3.5 y sacrebleu 2.5.1.

En generación original, T51 registra entre **0,1939 y 1,3792 ms por clip amortizado con batch32**; T42 visual registra 56,0743 ms con batch12 y lenguaje 0,6146 ms. Son tiempos de generación sobre poses preparadas. No incluyen cámara, extracción, espera de límites ni una medida batch1.

T51 usa un clip completo, duración final, muestreo fijo de 48 frames y estado inicial calculado a partir de toda la fuente. No implementa ni demuestra inferencia continua en tiempo real. Los resultados LSA64 de V6.2 y su candidato RGB no comparten esta tarea ni estos denominadores.

## Siguiente hipótesis, sin ejecutarla en esta auditoría

La evidencia justifica cambiar de objetivo de aprendizaje: probar una pérdida explícita de correspondencia/discriminación visual-textual que obligue a preferir la fuente correcta frente a fuentes negativas, conservando el control nuisance de igual capacidad y las reglas de separación. Es una hipótesis, no una garantía de solución. Más memorización FIT, más diversidad textual o un cambio aislado del límite de generación no resolverían por sí solos el problema demostrado por los controles.

No se seleccionó una red nueva con estos resultados, no se ajustaron umbrales o hiperparámetros, no se abrió TEST y no se promovió una versión.

## Evidencia reproducible

- `completed_t51_audit.json`: SHA-256 `246ba9b089169840287205aca447ee625dace3695c136e23539f9363cd5561a1`.
- `public_summary.json`: resumen compacto de agregados y procedencia, sin captions.
- `PREPARED_SHA256SUMS.json`: auditor y reglas léxicas fijados antes de abrir T51; SHA-256 `54cab0cbe7eb52ae33771fe1220e97733f12fa5a10ddf65a551ff4b2146b6704`.
- `original_run_api.json`: estado y commit originales consultados independientemente; SHA-256 `1e79a6f49bd51e2cce470bd9b6fe9069e8e2919de3faf71530e1caf5c97738a8`.
- `independent_interpretation.md`: lectura paralela de agregados sin acceso a captions; SHA-256 `b42a8af744ced4d6854b3eb6c9272b25ac33b36307b35878e9a7b5ea55cf89c9`.

El README de preparación documenta la ejecución del auditor y sus dependencias históricas. El reporte completo conserva los resultados por grabación, controles, comparaciones pareadas y casos léxicos identificados por hash.
