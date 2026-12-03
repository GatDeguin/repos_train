# T51: entrenamiento directo completo, resultado y estado verificable

**No hubo una mejora semántica robusta y no se promueve ningún modelo.** T51 terminó realmente: seis modelos directos, adquisición completa de 4.150 FIT y 144 CAL, selección por NLL CAL, generación y ocho condiciones por modelo. Se recuperaron los seis pesos y las predicciones privadas. El problema de tokens desconocidos quedó corregido; la fidelidad a la fuente sigue sin resolverse.

## Ejecución y selección

- [Run T51 47033788492](https://github.com/GatDeguin/repos_train/actions/runs/47033788492), job `144004839744`, éxito.
- [Productor e5b82fc3a8f65728b4c029cc2554be23a82adb0a](https://github.com/GatDeguin/repos_train/commit/e5b82fc3a8f65728b4c029cc2554be23a82adb0a), rama `lsat-t51-direct-full-fit`.
- Protocolo fijado antes de ejecutar: `research/T51_DIRECT_CAL_PROTOCOL.md`; implementación `tools/t51_direct_translation.py`, SHA256 `9b0f510937d48eeafdca15301741bca24e38c6906359a52df5b78892b35d143f`.
- FIT: 4.150 clips de 43 grabaciones. CAL: 144 clips de seis grabaciones disjuntas de FIT. Las identidades de señante no están certificadas. CAL es histórico y se usa para seleccionar; no es un banco ciego.
- Las 4.294 fuentes y sus NPZ derivados coincidieron por hash con los padres T41/T42. Se preservó cada ID previsto. Los arrays temporales del runner no se exportaron: estos recibos no constituyen una caché LSA-T persistente.
- Dos semillas, 511203 y 511204; relaciones, coordenadas raw y máscaras/reloj sin geometría; 216.144 parámetros por red. Misma inicialización y agenda por semilla. Doce épocas, 1.560 actualizaciones por red, batch 32, AdamW lr 0,002/weight_decay 0,004 y clip de gradiente 1.
- Cada checkpoint se eligió por mínimo NLL CAL con primer empate. Los seis quedaron congelados antes de generación libre y controles. Las épocas seleccionadas fueron 12/12/12 y 11/12/11, respectivamente.
- Se reinfirieron T42 visual y T42 lenguaje sobre los mismos 144 clips, con su tokenizador y su límite histórico de 90 tokens. T51 usa 123, derivado solo del máximo FIT. Los vocabularios difieren; sus NLL de tokens no son comparables.
- Se descargó y parseó el CSV global de anotaciones, incluidos bytes de todas las particiones. Solo los targets FIT/CAL permitidos entraron al ajuste, selección y métricas. No se adquirieron geometrías DEV/TEST. La reserva de 814 TEST/5 grabaciones estaba versionada antes del entrenamiento; no certifica ceguera absoluta del historial.

## Generación original: denominadores comunes

**144 clips, 2.049 palabras y 12.115 caracteres de referencia.** WER puede superar 100% por inserciones. No se elige retrospectivamente una semilla favorable ni se promueve el resultado con menor WER.

| Modelo | Exactas /144 | Ediciones de palabra | WER | CER | chrF++ | BLEU-4 | Salidas distintas | EOS /144 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 511203_relation | 1 | 3636 | 177.4524% | 135.2291% | 6.40692 | 0.66335 | 60 | 118 |
| 511203_raw | 1 | 3015 | 147.1449% | 115.5840% | 6.68840 | 0.84857 | 51 | 126 |
| 511203_nuisance | 0 | 10616 | 518.1064% | 485.6624% | 5.72005 | 0.05422 | 11 | 16 |
| 511204_relation | 0 | 2519 | 122.9380% | 104.7544% | 9.10662 | 0.54407 | 47 | 138 |
| 511204_raw | 0 | 2002 | 97.7062% | 83.1861% | 8.59475 | 0.16949 | 49 | 144 |
| 511204_nuisance | 0 | 2015 | 98.3407% | 83.8960% | 6.62630 | 0.06091 | 8 | 144 |
| t42_visual | 0 | 2033 | 99.2191% | 93.0087% | 2.04943 | 0.00000 | 2 | 124 |
| t42_language | 0 | 2046 | 99.8536% | 91.9521% | 2.23685 | 0.00000 | 1 | 144 |

Raw 511204 reduce 31 ediciones frente a T42 visual y 13 frente a nuisance de su semilla. La otra semilla raw empeora 982 ediciones frente a T42 visual. Relaciones empeora respecto de raw en ambas semillas. Estas comparaciones no sostienen una ganancia robusta: el mayor chrF++ de T51 coexiste con errores graves y fuerte variación entre semillas.

## Controles negativos ejecutados

WER sobre las mismas referencias, siempre144 clips. El vacío se muestra antes de la puerta de integridad para exponer el comportamiento crudo de la red.

| Modelo | Original | Cero geometría | Estático | Desordenado | Desorden geométrico/máscara fija | Invertido | Otra fuente | Vacío crudo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 511203_relation | 177.4524% | 266.0810% | 211.0786% | 139.7755% | 149.1947% | 149.2923% | 169.3509% | 98.1942% |
| 511203_raw | 147.1449% | 119.8145% | 153.2943% | 121.4739% | 108.1503% | 111.0298% | 147.3890% | 120.7418% |
| 511203_nuisance | 518.1064% | 518.1064% | 518.1064% | 537.5305% | 518.1064% | 524.3045% | 518.1064% | 98.3895% |
| 511204_relation | 122.9380% | 107.0766% | 142.8990% | 110.4441% | 110.7857% | 139.0434% | 110.8834% | 99.9512% |
| 511204_raw | 97.7062% | 101.6105% | 97.5598% | 104.2460% | 103.0747% | 101.0249% | 97.2182% | 297.7550% |
| 511204_nuisance | 98.3407% | 98.3407% | 98.3407% | 98.7311% | 98.3407% | 99.3167% | 98.3407% | 99.4143% |

En relaciones, desordenar o sustituir la fuente mejora WER en ambas semillas. Raw 511204 obtiene 97,7062% en original,97,5598% estático y97,2182% con otra fuente. Los controles no sostienen fidelidad temporal o correspondencia semántica fiable. Los donors tienen otra referencia y preferentemente la misma grabación; no son contradicciones lingüísticas certificadas.

La única coincidencia exacta de la primera semilla visual es el mismo clip en relaciones/raw. En relaciones también permanece exacto con geometría cero, estática y otra fuente; no puede presentarse como evidencia de comprensión visual.

La puerta geométrica se ejecutó antes del decoder: original 144 emisiones/0 abstenciones en cada red; cero geometría y vacío 0 entradas al decoder / 144 abstenciones en cada red. Su cobertura original es 100% y su exactitud condicional es 1/144 o 0/144, según la tabla. Evita emitir sin geometría manual observada; no calibra fidelidad semántica.

## Predicción de tokens, no Top-k de señas

Teacher forcing utiliza el prefijo correcto. El denominador es 4.718 tokens subléxicos CAL, incluido EOS. No debe confundirse con traducción libre o clasificación de señas.

| Modelo | Top-1 /4718 | Top-3 /4718 | Top-5 /4718 | Macro-F1 de tokens activos |
|---|---:|---:|---:|---:|
| 511203_relation | 994 | 1621 | 1969 | 0.127364 |
| 511203_raw | 973 | 1636 | 1961 | 0.125746 |
| 511203_nuisance | 935 | 1598 | 1931 | 0.119424 |
| 511204_relation | 972 | 1613 | 1947 | 0.120633 |
| 511204_raw | 945 | 1608 | 1936 | 0.124856 |
| 511204_nuisance | 949 | 1589 | 1915 | 0.126444 |

Las métricas por grabación están en `T51_STATE.json`; el detalle por token y por clip está en el artefacto privado. No existen clases de señas ni identidades de señante anotadas para producir aquí una macro-F1 por seña o un desglose por señante.

## Tokenizador y diagnóstico textual crítico

El BPE 1024 nuevo se ajustó solo con FIT, con cobertura 1 y byte fallback, sin reglas por palabra. El productor verificó roundtrip exacto en 4.150/4.150 FIT y 144/144 CAL, con 0 UNK. El hash es `26954d6572be6e40737603f5607464243fc85751764705de7659c050ea9538af`. La auditoría independiente reconstruyó los textos desde los IDs generados y no encontró UNK ni bytes UTF-8 inválidos en las hipótesis T51. El fallo de traducción no se explica por el techo del tokenizador que limitó T50.

Las reglas de auditoría se fijaron antes de abrir las hipótesis. Los ocho modelos omiten las 16 instancias de marcadores explícitos de negación presentes en 15 referencias, y ninguno conserva ninguna de las 35 menciones exactas escritas con dígitos presentes en 21 referencias. Algunos generan otros marcadores o cifras. Son discrepancias léxicas: no se certifica alcance de negación, equivalencia entre palabras y cifras, hechos frente al video, referentes o alucinación semántica general. No se computó BERTScore.

## Recursos, auditoría y recuperación

Runtime medido antes de exportar: **959.804s** de pared; CPU usuario735.055s y sistema25.642s; pico RSS2,154,064KiB. Cada entrenamiento tomó 29,629–34,797 s. Linux, Python3.13.18, Torch2.10.0+cpu, NumPy2.3.5, tres hilos. La adquisición domina el tiempo total.

Generación original amortizada por clip con batch 32: 0,194–1,379 ms. No incluye cámara ni extracción en vivo; no es latencia individual de streaming. El muestreo del clip completo y la media global para inicializar el decoder usan el final del clip. No se anuncia inferencia causal en vivo.

El auditor independiente pasó **145,081 comprobaciones**, sobre 50 reportes y 7.200 filas. Recalculó WER/CER/exactitud/diversidad/EOS, comparaciones pareadas y decodificación de IDs; verificó hashes, parámetros, agendas y selección. No repitió Torch local ni chrF++/BLEU, que se conservan como mediciones del productor. Los conteos de checks no son muestras estadísticas ni evidencia adicional de generalización.

Auditoría completa SHA256 `246ba9b089169840287205aca447ee625dace3695c136e23539f9363cd5561a1`. Artefacto privado **6,843,435bytes**, SHA256 `c83e81639fe51773481d1853aad234131d5f1d4a44c245f6423d6eb22ee842be`, con 21 archivos de contenido verificados y seis pesos, tokenizador, recibos y referencias/predicciones privadas. Su escritura persistente fue confirmada; no contiene la clave privada ni arrays del corpus.

El conector falló dos veces al leer directamente el log de 9.366.364bytes. [T51R run 47036659293](https://github.com/GatDeguin/repos_train/actions/runs/47036659293), productor `55739737240b30fbe55df9d60572ac54dc1cdd81`, copió ese log en ocho partes opacas con hashes. Los ocho jobs finalizaron con éxito. Se comprobaron offsets contiguos, SHA de cada parte y SHA global `115e3dbafc4f631d1c66a5feda61f56a915dc383137a5ff461653f722bdc5856`, y se descifraron localmente los 2.228 fragmentos del envelope original. No se repitió entrenamiento ni se envió la clave al runner. No se infiere un límite exacto del conector.

Todos los runners nuevos fueron estándar en repositorio público; no se solicitaron artifacts/cache nuevos ni servicios de pago. T51R realizó solamente copias del log existente.

## Estado acumulado y siguiente hipótesis

T50 probó aprendibilidad en 64 FIT: cuatro redes visuales 63/64, frente a 53–54/64 de máscaras/reloj, bajo el techo del tokenizador antiguo. Era memorización, no validación. T51 demuestra que ese resultado no se traslada automáticamente a la generación sobre grabaciones separadas.

T50D cerró 233/233 fuentes antes fallidas por HTTP429. TRAIN con recibo pasó 5.298→5.531; quedan 612 FIT sin recibo conocido, 510 de ellos de más de 20 s. No se conservaron esos arrays en T50D. El manifiesto de 612 quedó fijado como metadatos, sin presentarlo como reserva nueva.

El respaldo LSA64 conserva 3.200 secuencias reales y su hash `27cb2e8033f61816a41f110967808b1418a594516895e60932b0e6bafd7dc3b2`. V6.2 y el candidato RGB original se preservan con rollback; no se reevalúan aquí ni se mezclan sus denominadores con traducción. No se modifican main o dependencias de producción.

El diagnóstico de muestreo muestra 1.446/4.150 FIT y 49/144 CAL por debajo de 5 Hz únicos al fijar 48 posiciones. El antecedente T41 physical16 no ganó la medida estricta en la semilla recuperada (35/119 frente a 36/119) y costó 2,72×. Conservar más frames sigue siendo una hipótesis, no una mejora semántica demostrada.

El ataque siguiente cambia el objetivo de aprendizaje: exigir mayor verosimilitud de la referencia con su geometría correcta que con la de otro clip, manteniendo iguales máscaras y reloj. T52 se implementa por separado con CE emparejada y control nuisance idéntico; no hay resultados T52 en este cierre. El protocolo, semillas y peso del contraste se fijan antes de ejecutarlo. TEST sigue fuera de selección. No se promete que esta intervención resuelva traducción fiel.

## Reproducción

El workflow productor fija Actions y dependencias de investigación. Para auditar sin red, colocar el ZIP privado descifrado, los padres T41/T42 y los metadatos históricos según `t51/postrun_audit/README.md`, y ejecutar `audit_completed_t51.py` con el commit y run anteriores. `t51/recovery/assemble_t51r_logs.py` reconstruye el log; `recover_t51.py` valida el envelope localmente con la clave previamente preservada; `t51/build_closure.py` regenera este informe sin publicar captions. La evidencia auxiliar y las referencias parentales se conservan por separado. Ninguna comprobación aritmética sustituye una evaluación nueva o una cámara física.
