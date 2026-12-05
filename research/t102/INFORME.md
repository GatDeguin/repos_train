# SLT-LSA · T102 · 4 de diciembre de 2026

**Decisión. Conservar V6.2 Windows UTF-8/Python 3.14 como base estable.** La generación desde video real produjo frases con errores críticos de cantidad, y los controles sin información permitieron igualar o superar varios resultados del video correcto. Se obtuvieron dos mejoras medibles para el proyecto: referencias españolas temporizadas de mayor calidad para una obra y abstención explícita del decodificador ante secuencias vacías.

## Una obra completa, dos canales separados

Trabajamos con la interpretación de *Juanito y la luna*, cuento de Graciela Montes publicado por el Ministerio de Educación en Educ.ar. El video H.264 y el audio AAC comparten inicio y duran 151,52 s. La obra cambia de composición: primero aparece una intérprete en un recuadro pequeño, después el relato ocupa un panel grande con texto impreso a la izquierda y subtítulos al pie. Identificar el cambio permitió excluir la página y el subtítulo de la entrada del modelo. La ficha indica atribución, uso no comercial y compartir igual. El paquete incluye tiempos y código; el medio se obtiene de su editor. [Ficha y descarga de Educ.ar](https://www.educ.ar/recursos/154655/juanito-y-la-luna-en-lsa)

La extracción usó MediaPipe Holistic a 8 Hz. En la primera pasada un recorte fijo del inicio dio alguna mano en 264 de 1.212 instantes. El recorte específico del relato, con detección de su composición visual, dio 947/1.212 y ambas manos en 866. La segunda pasada es una adaptación de desarrollo sobre la misma obra. El sistema de geometría recibió la región de la persona. El español visible y el audio se usaron para construir y comprobar las referencias.

| Referencia de español en las mismas 16 ventanas | Coincidencia OCR–voz¹ | Tramos con apoyo léxico de la voz | Duración de esos tramos |
|---|---:|---:|---:|
| Franja inferior amplia | 0,271 | 12/34 | 18,48 s |
| Recuadro del subtítulo | 0,583 | 26/27 | 113,04 s |

¹ Jaccard de conjuntos de palabras de contenido. En el recuadro, la mayor coincidencia entre 15 desplazamientos circulares fue 0,215. Quince ventanas mejoraron y una empató. La muestra de audio de la obra está en el mismo reloj que sus imágenes. La regla exige estabilidad del OCR en dos muestras o más. Para corroborar un tramo se necesitan dos palabras de contenido compartidas o Jaccard ≥0,15. La transcripción de voz es automática. La equivalencia temporal y semántica entre cada subtítulo y la LSA aún requiere comprobación independiente.

## Lo que el intérprete permitió recuperar al modelo

Se aplicó el decodificador histórico T52 `511203_ce_raw` con sus pesos congelados. El modelo recibió sólo coordenadas normalizadas, máscaras y tiempos. La extracción del subtítulo determinó las fronteras de los 26 segmentos, de modo que esta prueba tampoco evalúa la capacidad de encontrar autónomamente el inicio o el fin de una frase.

| Entrada y referencia de la misma obra | Exactas | WER | CER | BLEU | chrF++ | BERTScore F1 |
|---|---:|---:|---:|---:|---:|---:|
| Geometría original, 15 ventanas de voz | 0/15 | 162,30 % | 133,07 % | 0,50 | 4,05 | 0,597 |
| Geometría original, 26 subtítulos | 0/26 | 169,35 % | 138,17 % | 0,29 | 3,55 | 0,606 |
| Mejor modelo fijo histórico 511204, geometría original, 26 subtítulos | 0/26 | 98,76 % | 91,81 % | 0,30 | 4,52 | 0,628 |
| Geometría en cero del 511203, máscara y tiempos reales, 26 subtítulos | 0/26 | 95,98 % | 87,91 % | 0,30 | 3,79 | 0,629 |

Para el comparador 511204, seleccionado por la WER histórica de T83, el control estático alcanzó 98,14 % de WER y 5,42 de chrF++ en los 26 subtítulos. El video auténtico obtuvo 98,76 % y 4,52. El modelo tampoco conservó las cuatro cantidades.

La WER de 169,35 % del primer modelo corresponde a 547 operaciones de edición sobre 323 palabras. Las inserciones permiten superar el 100 %. El original emitió en 26/26, produjo nueve textos distintos e incluyó once valores numéricos adicionales según el recuento de superficie. No coincidió con los cuatro valores de las referencias. El control con geometría en cero mejoró la WER de doce segmentos y empató en catorce. Los marcadores de negación preespecificados tuvieron cero ocurrencias en las referencias. La cantidad de casos impide estimar sensibilidad a la negación. Las omisiones y alucinaciones que no captura el recuento numérico carecen de adjudicación exhaustiva. Los dos cortes de esta obra se superponen y sus denominadores se informan por separado.

En la elección forzada de dos narraciones para dos fragmentos de igual duración, el protocolo estricto dio los siguientes resultados. La máscara y el reloj fueron idénticos entre las secuencias y controles. Una asignación es correcta si la suma de las dos puntuaciones favorece el orden auténtico. Para que sea recíproca, cada video debe preferir por separado su propio texto.

| Obra de desarrollo | Pares disjuntos | Original | Estático | Desordenado | Invertido | Recíprocos originales |
|---|---:|---:|---:|---:|---:|---:|
| Juanito, cuerpo y pista de voz de la obra | 7 | 1/7 | 4/7 | 3/7 | 6/7 | 0/7 |
| Bienvenida de Los Glaciares, cuerpo y audioguía separada | 6 | 2/6 | 3/6 | 2/6 | 3/6 | 0/6 |

Las entradas vacías y sin geometría empataron en 7/7 y 6/6 pares, respectivamente. El filtro adicional de acuerdo texto–voz de APN dejó cuatro pares, con los mismos dos aciertos para original, estático y desordenado. La grabación de APN dura 106,24 s y su audioguía en español dura 115,6352 s. Se usó una escala temporal lineal declarada de antemano. La persona tuvo manos detectadas en 848/850 instantes del recorte a 8 Hz, pero con buena visibilidad siguió faltando discriminación temporal. Las identidades de los señantes no se cotejaron con entrenamiento. [Programa de Parques Nacionales](https://www.argentina.gob.ar/parquesnacionales/audioguias-y-signoguias)

También se midió el costo de ocultar texto de APN en 107 cuadros. Al ocultar toda la franja inferior se pasó de 101 cuadros con lectura por OCR a cero y se perdieron 31 detecciones individuales de mano presentes en el original. Ocultar sólo las cajas detectadas redujo los cuadros con lectura a 60 y perdió tres detecciones. La pasada de verificación de OCR empleó otra configuración del mismo motor. La reducción muestra el costo de cada máscara y el texto residual.

## Comprobaciones históricas y abstención

En las referencias con un hecho cuantitativo evaluable, la generación libre conservó número y referente en 0/5 casos de T83B y 0/14 de calibración T52. Los códigos de grabación de los dos bancos son disjuntos. Se preseleccionó la primera cantidad escrita con dígitos cuyo referente, unidades y calificadores se podían resolver. Una revisión en español por un asistente, ciega a la condición de generación, comparó las respuestas. La cobertura de esta medida no incluye todos los modos de expresar cantidades en LSA.

Al ofrecer dos frases españolas idénticas salvo por un valor, el T52 prefirió la correcta en 3/5 y 5/14. Cada decisión coincidió con la obtenida al presentar entrada vacía y al presentar otro clip de la misma grabación. Se recuperaron las once poses que faltaban para completar los catorce objetivos de calibración. La inferencia local reprodujo las 78 generaciones históricas usadas para verificarla y 35 puntuaciones con error máximo inferior a 0,000001 nats/token. Las métricas de las 144 salidas CAL y de las 41 salidas compartidas por T83/T84 están desglosadas por grabación, junto con BLEU, chrF++, WER, CER, BERTScore y controles.

En el banco histórico compartido de 41, el comparador fijo 511204 hizo 659 errores sobre 679 palabras (97,05 % de WER). El reordenador T85 de probabilidad absoluta hizo 662 (97,50 %) y su control estático hizo 661. La variante diferencial hizo 1.363 (200,74 %). Los cuatro brazos auditados tuvieron 0/5 hechos cuantitativos correctos y 0/41 oraciones exactas. La colección de 597 textos candidatos de T85 pertenecía a esos 41 clips; su puntuación se informa en el banco que le corresponde.

**Abstención experimental.** Si no hay coordenadas observadas distintas de cero, el decodificador experimental devuelve una abstención antes de producir lenguaje. En el banco de 41 y en el subconjunto histórico de 17, la versión anterior emitía ante todos los controles vacíos y de geometría nula. La nueva emitió 0/41 y 0/17 en cada uno. En el video original hubo identidad exacta de tokens y terminación en los 58 casos. La regla no estima la fidelidad de una salida que tiene geometría y tampoco reconoce que la persona sea la equivocada.

## Base estable, recursos y alcance

Se recuperaron los dos ZIP originales y se verificaron sus huellas. El estable pasó 54/54 hashes internos y el RGB pasó 18/18 CRC, además de las huellas de pesos y selección. Se volvió a verificar la extracción LSA64 ya disponible: 3.200 archivos de poses, la grilla completa 64 clases × 10 señantes × 5 repeticiones y 3.220 contenidos comprobados por SHA-256. La verificación no requirió abrir matrices de test ni repetir el extractor.

En el banco histórico de 128, V6.2 obtuvo 100 y RGB 107; diez aciertos son exclusivos de RGB y tres de V6.2. Ambos clasificaron 123/128. Top-3 fue 89,06 % y 93,75 %, Top-5 fue 93,75 % y 94,53 %, y macro-F1 fue 0,758 y 0,823. Los dos señantes históricos aportaron +3/64 y +4/64 a RGB. El remuestreo por las 64 clases dio un intervalo descriptivo de 0 a 11,72 puntos sobre esos dos señantes. En la selección anterior, 218/256 frente a 227/256, hubo una pequeña regresión en Top-3 y Top-5. El CSV incluye ambas referencias por clase y señante. V6.2 Windows sigue siendo la opción estable confirmada por el usuario; los dos clasificadores de señas aisladas carecen de salida española continua comparable.

La extracción de la región principal de Juanito tomó 33,94 s para 151,52 s de archivo a 8 Hz. La inferencia del decodificador sobre los 26 segmentos ya disponibles tuvo p50 de 1,15 ms y p95 de 6,26 ms. Esas cifras excluyen captura, espera por límites y preparación de referencia. El pico de memoria de la generación antes de BERTScore fue aproximadamente 69 MiB. Se trabajó en una rama aislada y con cómputo local y estándar de GitHub Actions en un repositorio público. Esta ronda carece de medición de cámara física y de precisión por señante en traducción. Los bancos reservados para selección futura quedaron cerrados. [Ejecución verificable de APN](https://github.com/GatDeguin/repos_train/actions/runs/47465451025)

## Próxima intervención

Usar varias grabaciones con subtítulos temporalmente comprobables para entrenar una representación que distinga dos frases plausibles de la misma obra directamente desde manos, cara y cuerpo. Reservar obras completas antes de elegir modelos, y reservar por señante cuando su identidad esté documentada. Juanito y APN quedan marcadas como desarrollo ya examinado. El criterio de avance debe incluir recuperación de hechos y ventaja frente a vacío, geometría nula, estático y video equivocado antes de probar segmentación continua y latencia de cámara. Las métricas de español contra español sirven para construir estas referencias y detectar fugas. La decisión de promoción corresponde al resultado de LSA a español.
