# T52 — cierre medido y auditoría independiente

## Resultado y decisión

**T52 no alcanzó una mejora semántica robusta en LSA. No se promovió ningún modelo.** La intervención produjo una reducción real de WER para la representación de relaciones en ambas semillas, pero no mejoró la frecuencia de ranking correcto y no resolvió la generación. Las cuatro redes visuales contrastivas terminan con WER superior al 100%; los controles temporales siguen compitiendo con las entradas originales. El resultado útil es una comparación reproducida y una hipótesis contrastiva delimitada, no una nueva versión estable.

El [workflow 47039823279](https://github.com/GatDeguin/repos_train/actions/runs/47039823279) terminó con éxito. Su único job de investigación fue `144025057087`; los ocho jobs restantes copiaron shards opacos del mismo log, sin entrenar. El productor fue [`0362510b6bc07471b1bec4161e3aef3bb889c45d`](https://github.com/GatDeguin/repos_train/commit/0362510b6bc07471b1bec4161e3aef3bb889c45d). El auditor quedó fijado en [`cb218c421bebf8a8b68842c3ea95ddb4c646e857`](https://github.com/GatDeguin/repos_train/commit/cb218c421bebf8a8b68842c3ea95ddb4c646e857) mientras el productor seguía en ejecución, según el recibo API guardado.

La ejecución del auditor publicado pasó **256.486 comprobaciones principales y 110.927 comprobaciones de entrenamiento/pares**, sin modificar sus fuentes. Se verificaron 32 payloads, 98 reportes y 14.112 filas; los 14.112 decodificados desde IDs coinciden exactamente con el texto privado guardado. El manifiesto de preparación y sus nueve archivos permanecen intactos. Estas verificaciones certifican consistencia de evidencia, no calidad semántica.

## Protocolo y denominadores

Se repitieron ambas semillas 511203/511204, tres representaciones —relaciones, coordenadas y nuisance de máscaras/reloj/duración— y dos objetivos: CE original de T51 y CE más un término fijo de contraste de fuente con peso 1. Cada red tiene 216.144 parámetros, 21 tensores F32, 12 épocas y 1.560 actualizaciones. Los doce modelos se seleccionaron por mínima NLL CAL original, con primer empate exacto. El marcador de congelación precede todos los 110 marcadores de ranking/generación en el log recuperado.

FIT contiene 4.150 clips de 43 grabaciones y CAL 144 clips de seis grabaciones, con IDs y grabaciones disjuntos. No se certifican señantes distintos. Los hashes de fuentes, cachés derivadas y recibos coinciden con sus padres. Hay 13 clips FIT con menos de 48 frames nativos y 43 intervalos de sampling repetidos; el extractor conserva la máscara de derivada correspondiente. CAL no tiene repeticiones de sampling. Los arrays no se exportaron ni se reabrieron en esta auditoría.

Los denominadores de generación son **2.049 palabras y 12.115 caracteres de referencia**, 144 clips por reporte. El tokenizer FIT de 1.024 piezas y su byte fallback son los mismos de T51, con hash `26954d6572be6e40737603f5607464243fc85751764705de7659c050ea9538af`. FIT tiene 132.973 tokens objetivo, CAL 4.718, ambos incluyendo EOS. El techo fijado por FIT es 123 para las redes nuevas; T42 conserva su techo 90 y tokenizer propio. No se detectaron tokens UNK ni bytes fallback en las predicciones guardadas. No se recodificaron referencias BPE localmente.

**CAL es histórico y selecciona checkpoints.** No es un banco ciego, no se abrió DEV/TEST y no se cambió la selección después de ver generación o controles. Las métricas LSA64 V6.2/RGB corresponden a otra tarea y no comparten estos denominadores; no fueron reinferidas aquí. V6.2 no fue promovido ni reemplazado por T52.

## Generación libre frente a la CE repetida y T42

WER/CER/exactitud se recalcularon desde las predicciones privadas. WER y CER pueden superar 100% por inserciones. chrF++ y BLEU4 son mediciones reales del productor con sacrebleu 2.5.1, no una segunda ejecución local de esas métricas.

| Modelo | Exactas /144 | Ediciones /2.049 | WER % | CER % | chrF++ | BLEU4 |
| --- | --- | --- | --- | --- | --- | --- |
| 511203 CE relaciones | 1 | 3636 | 177.45 | 135.23 | 6.4069 | 0.6634 |
| 511203 CE coordenadas | 1 | 3015 | 147.14 | 115.58 | 6.6884 | 0.8486 |
| 511203 CE nuisance | 0 | 10616 | 518.11 | 485.66 | 5.7200 | 0.0542 |
| 511203 CE+contraste relaciones | 0 | 3040 | 148.37 | 120.54 | 6.4319 | 0.5080 |
| 511203 CE+contraste coordenadas | 1 | 2734 | 133.43 | 109.27 | 6.4449 | 0.8955 |
| 511203 CE+contraste nuisance | 0 | 10616 | 518.11 | 485.66 | 5.7200 | 0.0542 |
| 511204 CE relaciones | 0 | 2519 | 122.94 | 104.75 | 9.1066 | 0.5441 |
| 511204 CE coordenadas | 0 | 2002 | 97.71 | 83.19 | 8.5948 | 0.1695 |
| 511204 CE nuisance | 0 | 2015 | 98.34 | 83.90 | 6.6263 | 0.0609 |
| 511204 CE+contraste relaciones | 0 | 2314 | 112.93 | 100.78 | 7.6134 | 0.5168 |
| 511204 CE+contraste coordenadas | 0 | 2614 | 127.57 | 109.39 | 7.3984 | 0.5023 |
| 511204 CE+contraste nuisance | 0 | 2015 | 98.34 | 83.90 | 6.6263 | 0.0609 |
| T42 visual | 0 | 2033 | 99.22 | 93.01 | 2.0494 | 0.0000 |
| T42 lenguaje | 0 | 2046 | 99.85 | 91.95 | 2.2369 | 0.0000 |

La repetición CE produce **seis pesos byte a byte idénticos a T51** y 6.912 predicciones idénticas en sus ocho condiciones; T42 también repite sus 288 predicciones. Por tanto, la referencia de comparación está verificada con el mismo protocolo, no sustituida por un modelo distinto.

Relaciones con contraste reduce 596/205 ediciones, pero baja chrF++ en la segunda semilla y no obtiene ninguna frase exacta. Coordenadas reduce 281 ediciones en 511203 y agrega 612 en 511204. El único exacto de coordenadas 511203 es el mismo caso histórico de cuatro palabras/24 caracteres; no hay exactos originales nuevos. Su clip se identifica por SHA `f59d28f0785585308623483fb203041f65efe944f8878a7cec65cf194ed825ae`, sin publicar el texto. En esa red contrastiva el exacto desaparece bajo todos los controles; esa observación de un solo caso no demuestra fidelidad general. Coordenadas 511204 obtiene un exacto solamente en estático.

### Longitud, diversidad y latencia

| Modelo | Palabras generadas | Salidas distintas /144 | EOS /144 | ms/clip amortizados |
| --- | --- | --- | --- | --- |
| 511203 CE relaciones | 2613 | 60 | 118 | 1.1339 |
| 511203 CE coordenadas | 1967 | 51 | 126 | 1.1377 |
| 511203 CE nuisance | 10518 | 11 | 16 | 1.1560 |
| 511203 CE+contraste relaciones | 2016 | 94 | 120 | 1.1546 |
| 511203 CE+contraste coordenadas | 1741 | 82 | 120 | 1.1423 |
| 511203 CE+contraste nuisance | 10518 | 11 | 16 | 1.1620 |
| 511204 CE relaciones | 1451 | 47 | 138 | 0.8242 |
| 511204 CE coordenadas | 783 | 49 | 144 | 0.2244 |
| 511204 CE nuisance | 729 | 8 | 144 | 0.1868 |
| 511204 CE+contraste relaciones | 1118 | 82 | 138 | 0.8378 |
| 511204 CE+contraste coordenadas | 1425 | 89 | 136 | 1.0094 |
| 511204 CE+contraste nuisance | 729 | 8 | 144 | 0.1846 |
| T42 visual | 288 | 2 | 124 | 56.8734 |
| T42 lenguaje | 288 | 1 | 144 | 0.6490 |

Las reducciones de WER de relaciones acompañan salidas más cortas: 2.613→2.016 y 1.451→1.118 palabras. Es una asociación observada, no una prueba de la causa del cambio. Más diversidad tampoco certifica mejor contenido. Las salidas nuisance de 511203 sobre-generan 10.518 palabras y terminan en EOS solo 16/144 veces; su mal WER no constituye evidencia positiva de comprensión visual en los otros modelos.

Los tiempos de esta tabla son generación amortizada por clip con batch 32, o batch 12 para T42. Excluyen captura, extractor, detección de límites y comportamiento batch 1. No se midió cámara, streaming ni latencia extremo a extremo.

## Sensibilidad a las seis grabaciones

Δ significa contraste menos CE; valores negativos reducen errores. Se presentan ambas semillas por separado. El cálculo al retirar una grabación resta sus errores y palabras de los totales, conservando los mismos pesos y checkpoints. No reentrena, no reselecciona, no es validación cruzada, bootstrap, intervalo ni significación estadística. Los 144 clips no se tratan como observaciones independientes.

| Semilla y representación | Δ ediciones | Δ WER pp | Grabaciones mejor/igual/peor | Rango Δ WER por grabación, pp | Rango al quitar una grabación, pp |
| --- | --- | --- | --- | --- | --- |
| 511203_relation | -596 | -29.09 | 4/0/2 | -123.73 a +25.71 | -45.96 a -16.77 |
| 511203_raw | -281 | -13.71 | 2/1/3 | -47.56 a +52.12 | -22.28 a -2.41 |
| 511203_nuisance | 0 | +0.00 | 0/6/0 | +0.00 a +0.00 | +0.00 a +0.00 |
| 511204_relation | -205 | -10.00 | 4/0/2 | -53.22 a +19.39 | -19.24 a -5.90 |
| 511204_raw | 612 | +29.87 | 1/0/5 | -1.90 a +63.16 | +26.84 a +33.50 |
| 511204_nuisance | 0 | +0.00 | 0/6/0 | +0.00 a +0.00 | +0.00 a +0.00 |

El signo favorable de relaciones se conserva al retirar cualquier grabación, pero empeora dos de las seis en cada semilla. Coordenadas 511203 depende de mejoras en dos grabaciones, con tres regresiones y un empate; coordenadas 511204 empeora cinco de seis y la regresión se conserva en los seis cálculos de exclusión. `completed_t52_audit.json` y `public_summary.json` conservan los valores completos por ID de grabación.

## Ranking condicionado por el target: margen no equivale a acierto

Los 4.150 pares FIT y 144 pares CAL usan donantes de la misma grabación, con referencia normalizada diferente. Se reconstruyó exactamente la elección por duración, longitud y desempate hash, y la agenda a partir de las longitudes exportadas. No hubo pares sin puntos comunes ni sin soporte manual común. Los recibos de nuisance positivo/negativo son byte-idénticos y los clocks se reconstruyeron sin geometría. Donantes con referencias distintas no certifican proposiciones contradictorias.

La comparación de NLL recibe el target verdadero completo bajo teacher forcing. El positivo usa geometría del anchor y el negativo la del donor, ambos con máscara AND, reloj y duración del anchor. El margen es NLL negativa menos positiva; se cuenta empate si su magnitud es ≤1e−6 y se concede medio punto. No es precisión de traducción libre.

| Modelo | Victorias | Empates | Derrotas | Score con medio empate % | Margen medio NLL |
| --- | --- | --- | --- | --- | --- |
| 511203 CE relaciones | 81 | 0 | 63 | 56.25 | 0.026740 |
| 511203 CE coordenadas | 86 | 0 | 58 | 59.72 | 0.021340 |
| 511203 CE nuisance | 0 | 144 | 0 | 50.00 | 0.000000 |
| 511203 CE+contraste relaciones | 76 | 0 | 68 | 52.78 | 0.052830 |
| 511203 CE+contraste coordenadas | 81 | 0 | 63 | 56.25 | 0.050106 |
| 511203 CE+contraste nuisance | 0 | 144 | 0 | 50.00 | 0.000000 |
| 511204 CE relaciones | 82 | 0 | 62 | 56.94 | 0.020925 |
| 511204 CE coordenadas | 90 | 0 | 54 | 62.50 | 0.046959 |
| 511204 CE nuisance | 0 | 144 | 0 | 50.00 | 0.000000 |
| 511204 CE+contraste relaciones | 82 | 0 | 62 | 56.94 | 0.050023 |
| 511204 CE+contraste coordenadas | 83 | 0 | 61 | 57.64 | 0.053303 |
| 511204 CE+contraste nuisance | 0 | 144 | 0 | 50.00 | 0.000000 |

El margen medio sube en las cuatro redes visuales, mientras las victorias bajan o empatan: relaciones 81→76 y 82→82; coordenadas 86→81 y 90→83. Nuisance produce 144 empates y score 0,5 en todos sus casos. Presentar solo el margen habría exagerado el resultado. Las NLL originales seleccionadas también empeoran en las cuatro redes visuales contrastivas.

## Controles negativos: WER porcentual del decoder sin gate

| Modelo | Original | Sin geometría | Estático | Desordenado | Desord. con máscara fija | Invertido | Otra fuente | Vacío |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 511203 CE relaciones | 177.45 | 266.08 | 211.08 | 139.78 | 149.19 | 149.29 | 169.35 | 98.19 |
| 511203 CE coordenadas | 147.14 | 119.81 | 153.29 | 121.47 | 108.15 | 111.03 | 147.39 | 120.74 |
| 511203 CE nuisance | 518.11 | 518.11 | 518.11 | 537.53 | 518.11 | 524.30 | 518.11 | 98.39 |
| 511203 CE+contraste relaciones | 148.37 | 158.37 | 254.61 | 124.26 | 130.31 | 133.58 | 137.34 | 121.13 |
| 511203 CE+contraste coordenadas | 133.43 | 485.75 | 185.85 | 124.11 | 127.33 | 115.96 | 138.75 | 99.61 |
| 511203 CE+contraste nuisance | 518.11 | 518.11 | 518.11 | 537.53 | 518.11 | 524.30 | 518.11 | 98.44 |
| 511204 CE relaciones | 122.94 | 107.08 | 142.90 | 110.44 | 110.79 | 139.04 | 110.88 | 99.95 |
| 511204 CE coordenadas | 97.71 | 101.61 | 97.56 | 104.25 | 103.07 | 101.02 | 97.22 | 297.76 |
| 511204 CE nuisance | 98.34 | 98.34 | 98.34 | 98.73 | 98.34 | 99.32 | 98.34 | 99.41 |
| 511204 CE+contraste relaciones | 112.93 | 196.93 | 161.79 | 112.35 | 106.98 | 108.15 | 126.84 | 385.26 |
| 511204 CE+contraste coordenadas | 127.57 | 312.15 | 100.98 | 114.69 | 105.08 | 104.00 | 144.46 | 110.10 |
| 511204 CE+contraste nuisance | 98.34 | 98.34 | 98.34 | 98.73 | 98.34 | 99.32 | 98.34 | 99.41 |

"Sin geometría" conserva máscaras, tiempos y duración con coordenadas cero. "Vacío" elimina además las máscaras. "Desord. con máscara fija" permuta coordenadas y conserva máscaras/reloj. "Otra fuente" conserva el control T51 de donor geométrico y máscara/reloj del anchor, diferente del test de ranking con máscara común. Los T42 se reejecutaron únicamente en original; no se inventan controles adicionales de esos baselines.

Los controles temporales contradicen una lectura de mejora robusta: relaciones 511203 tiene 148,37% original frente a 124,26% desordenado; relaciones 511204 tiene 112,93% frente a 106, 98% desordenando geometría con máscara fija. Coordenadas 511204 tiene 127,57% original frente a 100, 98% estático y 104,00% invertido. En relaciones 511203, otra fuente también mejora WER. Sensibilidad visual o una distancia textual menor no bastan para afirmar que el significado correcto proviene de la seña.

### Gate y nuisance

El gate ejecutado acepta 144/144 originales en cada modelo, sin abstenciones semánticas. La precisión condicional exacta es 1/144 para las dos CE visuales de 511203 y para su coordenadas contrastivo; es 0 en los demás. En cero/vacío se abstiene 144/144, con **cero invocaciones del decoder**, y la precisión condicional queda indefinida. Las cifras de cero/vacío de la tabla anterior son auditoría del decoder crudo, no emisiones del producto luego del gate. Este gate comprueba integridad geométrica, no confianza ni fidelidad.

El smoke real midió gradiente nuisance máximo absoluto **5,4744305089e−8**, menor al umbral fijado pero no cero exacto. La pérdida nuisance se mantiene a ≈1,90e−9 de ln(2). Los pesos CE y contraste divergen en 179.443/179.173 parámetros, con L2**0,0315688/0,0128416**, máximos absolutos **0,00402514/0,00457446** y L2 relativo **0,000159087/0,000064867**. No se presupone identidad ni se asigna toda la divergencia a una causa única.

Pese a esas diferencias, los originales nuisance y todas sus condiciones no vacías generan lo mismo. Solo cambia una de 144 salidas blank en 511203: una edición de palabra y cuatro de carácter adicionales; el gate se abstiene de ese input. Los rankings nuisance siguen empatados exactamente en los 144 pares.

## Negación y números: diagnóstico literal, sin certificación factual

Se preservaron las reglas anteriores: marcadores autónomos `no/nunca/jamás/tampoco` y menciones con dígitos conservando signo/puntuación. Las referencias contienen 16 marcadores en 15 clips y 35 menciones numéricas en 21 clips.

| Modelo | Negaciones omitidas /16 | Negaciones insertadas | Menciones numéricas omitidas /35 | Menciones numéricas insertadas |
| --- | --- | --- | --- | --- |
| 511203 CE nuisance | 16 | 0 | 35 | 1 |
| 511203 CE coordenadas | 16 | 2 | 35 | 148 |
| 511203 CE relaciones | 16 | 1 | 35 | 115 |
| 511203 CE+contraste nuisance | 16 | 0 | 35 | 1 |
| 511203 CE+contraste coordenadas | 16 | 10 | 35 | 325 |
| 511203 CE+contraste relaciones | 15 | 23 | 35 | 140 |
| 511204 CE nuisance | 16 | 0 | 35 | 1 |
| 511204 CE coordenadas | 16 | 1 | 35 | 21 |
| 511204 CE relaciones | 16 | 23 | 35 | 16 |
| 511204 CE+contraste nuisance | 16 | 0 | 35 | 1 |
| 511204 CE+contraste coordenadas | 16 | 0 | 35 | 27 |
| 511204 CE+contraste relaciones | 16 | 2 | 35 | 51 |
| T42 lenguaje | 16 | 0 | 35 | 0 |
| T42 visual | 16 | 0 | 35 | 20 |

Relaciones contrastivas 511203 conserva un solo marcador de referencia y omite 15/16; los otros modelos omiten 16/16. Todos omiten 35/35 menciones numéricas literales. Las inserciones de la tabla son discrepancias de multiconjuntos, **no un conteo certificado de alucinaciones**. No se interpretan alcance de negación, valores, unidades, equivalencias con palabras numéricas o paráfrasis. Una coincidencia léxica tampoco prueba un hecho correcto. Referentes, omisiones semánticas y fidelidad factual del video permanecen sin evaluar. No se usaron estas mediciones para elegir modelos.

## Top-k y F1 bajo teacher forcing

Los siguientes denominadores son 4.718 subwords incluyendo EOS. No son Top-k de señas ni de frases traducidas. Se comprobó la aritmética de rangos y F1; los logits no se reinfirieron localmente. La NLL no se compara con T42, cuyo tokenizer es distinto.

| Modelo | Época | NLL CAL | Top-1 /4.718 | Top-3 /4.718 | Top-5 /4.718 | Macro-F1 token |
| --- | --- | --- | --- | --- | --- | --- |
| 511203 CE relaciones | 12 | 4.044521 | 994 | 1621 | 1969 | 0.127364 |
| 511203 CE coordenadas | 12 | 4.057025 | 973 | 1636 | 1961 | 0.125746 |
| 511203 CE nuisance | 12 | 4.064315 | 935 | 1598 | 1931 | 0.119424 |
| 511203 CE+contraste relaciones | 11 | 4.119832 | 936 | 1570 | 1907 | 0.119025 |
| 511203 CE+contraste coordenadas | 11 | 4.114598 | 933 | 1577 | 1916 | 0.117924 |
| 511203 CE+contraste nuisance | 12 | 4.064313 | 935 | 1598 | 1931 | 0.119424 |
| 511204 CE relaciones | 11 | 4.078011 | 972 | 1613 | 1947 | 0.120633 |
| 511204 CE coordenadas | 12 | 4.082791 | 945 | 1608 | 1936 | 0.124856 |
| 511204 CE nuisance | 11 | 4.091335 | 949 | 1589 | 1915 | 0.126444 |
| 511204 CE+contraste relaciones | 11 | 4.125655 | 959 | 1584 | 1895 | 0.121713 |
| 511204 CE+contraste coordenadas | 11 | 4.138396 | 929 | 1555 | 1903 | 0.117156 |
| 511204 CE+contraste nuisance | 11 | 4.091330 | 949 | 1589 | 1915 | 0.126444 |

## Recursos y artefactos

El productor informa **1589.880s** de pared antes de exportar, **2534.823s** CPU usuario y **82.265s** CPU sistema, con tres threads. La suma de las doce llamadas de entrenamiento es **804.440s** y comprende el trabajo reportado por esas funciones, no toda la adquisición. RSS máximo **5,589,852 KiB**, aproximadamente **5.331 GiB**. Runtime: Python 3.13.18, Torch 2.10.0+cpu, NumPy 2.3.5, sentencepiece 0.2.1, safetensors 0.7.0 y sacrebleu 2.5.1. BERTScore no estuvo calculado. No se registraron artifacts de Actions ni se exportó caché de coordenadas.

| Evidencia | Identidad |
|---|---|
| ZIP privado, 14.158.067 bytes | `3907e9afd35005ff5a99e70a64bfa594e73a25f6a73671186d7383121b442590` |
| Log productor, 19.362.967 bytes | `f921e25476dd80ac362e07e7f90a73e04d2d8976dd8188a95672cecd27b360a7` |
| Manifiesto de 32 payloads | `ce3188914ab1ae10781877024bd16b48f3c55f3bc1dbf02b761e7ed3a51fbad7` |
| Auditor fijado antes de resultados | `5ba3e826e7ea9fd832a8ac31db5061cb0462972eb4c8cc8eaa212c6f62eda35b` |
| Auditoría completada | `7552bc1fb7df95bd1709c88a1d9b0df13a27c8d1845dc10baa9fb9e56257edf9` |

`completion_provenance.json` enlaza los API guardados, hashes, cronología de marcadores y los ocho relays exitosos. `public_summary.json` contiene exclusivamente agregados, IDs de grabación y hashes. `completed_t52_audit.json` conserva el detalle reproducible sin captions. El ZIP privado conserva pesos/tokenizer/predicciones para el usuario autorizado; este informe no los publica.

## Reproducción y siguiente intervención

El comando completo está en el README de preparación. Se ejecutó el snapshot publicado una sola vez sobre el payload recuperado y pasó sin correcciones. Los scripts `summarize_completed_t52.py` y `render_completed_t52.py` regeneran los agregados y este informe desde el resultado de esa auditoría, sin inferencia, entrenamiento ni lectura adicional de captions.

La intervención siguiente de mayor valor debe cambiar la hipótesis: comprobar cobertura, calidad y correspondencia temporal de la evidencia visual en material FIT predefinido y disjunto antes de otro entrenamiento, manteniendo bancos de evaluación reservados. T52 no justifica barrer el peso del contraste sobre CAL, elegir solo una semilla favorable o abrir TEST. La causa de la generalización deficiente sigue sin demostrarse. No se promete que otra ejecución resolverá la traducción fiel desde cámara.
