# T51 — interpretación independiente de los agregados

## Conclusión

**Este ensayo no respalda una mejora semántica defendible ni una promoción de modelo.** La representación de relaciones tiene un NLL teacher-forced algo menor que raw y nuisance en ambas seeds, pero empeora WER y CER frente a raw en las dos. La comparación con nuisance cambia de dirección entre seeds. Varias perturbaciones de fuente/orden mejoran el WER de relación, de modo que no aparece una ventaja coherente de generación al conservar la entrada original.

La conclusión se limita a **CAL histórico de 144 clips**, utilizado además para elegir checkpoints. Es evidencia descriptiva de este ensayo, no una estimación independiente de generalización ni una prueba de incapacidad de la arquitectura. No se seleccionó un modelo a partir de estos resultados.

## Alcance y procedencia

Lectura autorizada únicamente de `results.json`, `checkpoint.json` y `runtime.json` dentro de `/workspace/scratch/a2269b678626/t51/recovery/artifact`. No se abrieron captions, predicciones textuales privadas, pesos, corpus ni archivos DEV/TEST. Se utilizaron los resúmenes y los campos numéricos/hashes por clip de `results.json` para calcular diferencias pareadas. WER/CER se contrastaron con los conteos numéricos exportados; chrF++ y BLEU son valores reportados por el productor, no recalculados aquí.

El runtime identifica el commit `e5b82fc3a8f65728b4c029cc2554be23a82adb0a`. El run `47033788492` y job `144004839744` fueron comunicados por el auditor principal. Esta interpretación no sustituye su auditoría integral ni convierte un eventual fallo del auditor en un resultado del modelo.

| Entrada leída | SHA-256 |
| --- | --- |
| `results.json` | `4c06947ec014c1e987bd0687481a61f1363f57a71603ba6d3900f20ea620b38c` |
| `checkpoint.json` | `f985e592fa4267ab91d93d3606caec320aebd500023327c098ffdcf4f8a93fa3` |
| `runtime.json` | `12283aa8b63c39718b82f46a096581665f26fdd20236572f726549d3bb392e99` |

## Generación original: seis redes y dos referencias T42

Cada fila usa los mismos **144 clips, 2.049 palabras y 12.115 caracteres de referencia**. WER y CER se expresan en porcentaje y pueden superar 100% por las inserciones. chrF++ y BLEU-4 mantienen sus escalas habituales 0–100. EOS es el número de clips cuya generación alcanzó el token de fin.

| Modelo | Exactos / 144 | WER % | CER % | chrF++ | BLEU-4 | EOS / 144 | Salidas distintas |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 511203 relation | 1 | 177,45 | 135,23 | 6,407 | 0,663 | 118 | 60 |
| 511203 raw | 1 | 147,14 | 115,58 | 6,688 | 0,849 | 126 | 51 |
| 511203 nuisance | 0 | 518,11 | 485,66 | 5,720 | 0,054 | 16 | 11 |
| 511204 relation | 0 | 122,94 | 104,75 | 9,107 | 0,544 | 138 | 47 |
| 511204 raw | 0 | 97,71 | 83,19 | 8,595 | 0,169 | 144 | 49 |
| 511204 nuisance | 0 | 98,34 | 83,90 | 6,626 | 0,061 | 144 | 8 |
| T42 visual | 0 | 99,22 | 93,01 | 2,049 | 0,000 | 124 | 2 |
| T42 language | 0 | 99,85 | 91,95 | 2,237 | 0,000 | 144 | 1 |

Los dos aciertos de la seed 511203 pertenecen al **mismo clip**: uno en relation y uno en raw. Por tanto, no son dos clips exactos distintos. Las demás redes directas y ambas referencias T42 tienen cero exactos en este panel.

Los scores de solapamiento chrF++/BLEU de las redes T51 superan los de T42 en estas filas, y sus salidas son más diversas. Eso constituye una diferencia textual descriptiva. No implica por sí solo fidelidad al contenido de señas: las cifras de WER/CER son altas y los controles no sostienen una ventaja robusta de la fuente correcta. T42 tiene 1.642.112 parámetros frente a 216.144 de cada red directa, conserva su propio tokenizer y reporta roundtrip exacto en 140/144 referencias; esta comparación no aísla una sola modificación.

## Relación frente a los controles de capacidad equivalente

Las diferencias siguientes son **relation menos comparador**, en los mismos clips. Un valor positivo de ΔWER/ΔCER significa más errores para relation. Los cambios de NLL son teacher-forced dentro del mismo tokenizer T51.

| Seed y comparador | Δ errores de palabra | ΔWER, puntos porcentuales | ΔCER, puntos porcentuales | ΔchrF++ | ΔNLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| 511203: relation − raw | +621 | +30,31 | +19,65 | −0,281 | −0,012504 |
| 511204: relation − raw | +517 | +25,23 | +21,57 | +0,512 | −0,004780 |
| 511203: relation − nuisance | −6.980 | −340,65 | −350,43 | +0,687 | −0,019794 |
| 511204: relation − nuisance | +504 | +24,60 | +20,86 | +2,480 | −0,013324 |

Frente a raw, relation mejora el conteo de errores por clip en 23, empata en 79 y empeora en 42 clips de la primera seed; en la segunda, mejora en 32, empata en 74 y empeora en 38. El total de errores de relation es mayor en 4/6 recordings de la primera seed y 5/6 de la segunda. Son descripciones pareadas, no pruebas de significación ni intervalos de confianza de un test independiente.

La aparente gran ventaja frente a nuisance en la primera seed no se replica en la segunda. Nuisance 511203 produce **10.518 palabras**, frente a 2.049 de referencia, y carece de EOS en **128/144 clips**. Nuisance 511204 produce 729 palabras y termina con EOS en los 144 clips. Esta diferencia de comportamiento de generación es sustancial pese a que sus NLL CAL seleccionados son cercanos: 4,064315 y 4,091335.

## Controles de entrada

La tabla muestra WER % del **decoder sin gate**, incluida la medición previa al gate de zero y blank. Esas dos condiciones no emiten traducciones cuando se aplica el gate.

| Modelo | Original | Zero | Static | Shuffle | Mask shuffle | Reverse | Wrong source | Blank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 511203 relation | 177,45 | 266,08 | 211,08 | 139,78 | 149,19 | 149,29 | 169,35 | 98,19 |
| 511203 raw | 147,14 | 119,81 | 153,29 | 121,47 | 108,15 | 111,03 | 147,39 | 120,74 |
| 511203 nuisance | 518,11 | 518,11 | 518,11 | 537,53 | 518,11 | 524,30 | 518,11 | 98,39 |
| 511204 relation | 122,94 | 107,08 | 142,90 | 110,44 | 110,79 | 139,04 | 110,88 | 99,95 |
| 511204 raw | 97,71 | 101,61 | 97,56 | 104,25 | 103,07 | 101,02 | 97,22 | 297,76 |
| 511204 nuisance | 98,34 | 98,34 | 98,34 | 98,73 | 98,34 | 99,32 | 98,34 | 99,41 |

En relation, sustituir la fuente mejora WER en **8,10 y 12,05 puntos**; mezclar coordenadas conservando máscaras/reloj lo mejora en **28,26 y 12,15 puntos**. El shuffle conjunto también mejora WER en ambas seeds. Static empeora WER en ambas y reverse tiene direcciones opuestas. No aparece un patrón uniforme de degradación al retirar o alterar información dinámica.

Las salidas sí dependen de la entrada: wrong_source cambia los hashes de predicción de relation en **131/144 y 120/144 clips**. Esa sensibilidad demuestra influencia de la entrada en el decoder, pero no identifica que esa influencia preserve el significado. Los donantes tienen otra referencia textual, no una oposición semántica certificada, y no todas las transformaciones deben destruir necesariamente todo el contenido; la conclusión es insuficiencia de evidencia semántica, no una equivalencia entre control y etiqueta semántica adversa.

Nuisance conserva exactamente sus métricas en zero, static, mask_shuffle y wrong_source, como corresponde a su falta de coordenadas. En original, el gate admite 144/144 clips para las seis redes: dos redes tienen un solo acierto y las otras cuatro tienen cero. En zero y blank, bloquea 144/144 clips y realiza cero llamadas al decoder de la ruta gated. Es evidencia de funcionamiento de una comprobación geométrica de integridad, no de abstención calibrada por corrección semántica.

## Checkpoints y runtime

| Modelo | Época seleccionada | NLL CAL | Top-1 token % | Top-5 token % |
| --- | ---: | ---: | ---: | ---: |
| 511203 relation | 12 | 4,044521 | 21,07 | 41,73 |
| 511203 raw | 12 | 4,057025 | 20,62 | 41,56 |
| 511203 nuisance | 12 | 4,064315 | 19,82 | 40,93 |
| 511204 relation | 11 | 4,078011 | 20,60 | 41,27 |
| 511204 raw | 12 | 4,082791 | 20,03 | 41,03 |
| 511204 nuisance | 11 | 4,091335 | 20,11 | 40,59 |

Cada evaluación teacher-forced usa **4.718 tokens incluyendo EOS**. Esos porcentajes no son Top-k de señas ni de traducciones completas. Los seis registros declaran 12 épocas ejecutadas, 1.560 pasos y recarga exacta. El NLL online FIT baja aproximadamente de 5,69–5,70 a 3,73–3,79 en todas las ramas, incluida nuisance: el aprendizaje de la función de entrenamiento no basta para atribuir la mejora a contenido visual.

Runtime reportado: Python 3.13.18, Torch 2.10.0+cpu, NumPy 2.3.5 y tres threads. El tiempo de `main` antes del export es **959,80 s**, y la suma de tiempos de entrenamiento de las seis redes es **197,81 s**. RSS máximo: 2.154.064 KiB, aproximadamente 2,05 GiB. Estos tiempos corresponden al procesamiento offline; no miden captura de cámara ni latencia de un sistema en vivo.

La lectura defendible es: hubo ajuste del objetivo teacher-forced, mayor diversidad/solapamiento textual frente a T42 y sensibilidad a la geometría, pero **no una ventaja consistente de generación semánticamente fiel de la representación de relaciones**. CAL fue utilizado para seleccionar checkpoints, las métricas son textuales y no hay anotación factual visual independiente en esta lectura.
