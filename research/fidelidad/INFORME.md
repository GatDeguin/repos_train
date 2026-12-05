# ¿Se conserva el significado de cada video?

**Decisión del 5 de diciembre de 2026.** La calibración ensayada empeoró la identificación del texto de cada clip. Los dos decodificadores omitieron los ocho hechos revisados en una obra externa. La versión estable sigue siendo V6.2. La segunda obra reservada y el test oficial quedan cerrados.

## LSA-T en el mismo banco para reconocimiento y generación

Se usaron los 29 pares completos que T122 había reservado por metadatos. Son 58 clips de tres grabaciones de DEV, separados por grabación del ajuste de T116. Las tres grabaciones tenían exposición histórica en el proyecto. La coincidencia de las huellas de la entrada H543 comprueba que ambos experimentos usaron los mismos archivos. Los 29 pares tienen dos vectores de referencia distintos, 57 de los 58 clips contienen al menos un factor conocido.

| Modelo y tarea | Preferencias individuales correctas | Pares con ambas preferencias correctas | Asignación conjunta correcta |
|---|---:|---:|---:|
| T116, factores del texto ofrecido | 28/58 | 0/29 | 12/29 |
| T116, otra secuencia de la misma grabación | 30/58 | 1/29 | 18/29 |
| T52 511204, dos textos ofrecidos | 31/58 | 2/29 | 22/29 |
| T52 511204, primero genera libremente | 14/58 | 1/29 | 6/29 |
| T52 511203, dos textos ofrecidos | 29/58 | 0/29 | 22/29 |
| T52 511203, primero genera libremente | 21/58 | 3/29 | 9/29 |

Una asignación conjunta compara cuánto mejora la suma al emparejar ambos videos con los textos correspondientes. Puede ganar aunque los dos clips prefieran la misma frase. El criterio recíproco exige que cada clip prefiera su propia frase por separado. T116 puntúa factores. En T52 se usó la log-probabilidad media por token al ofrecer las opciones y, en otra medición, la similitud por edición entre texto libre y cada referencia. En la generación libre de 511204 hubo 25 empates individuales. Los empates siguen en el denominador.

511204, escogido por resultados históricos previos, generó 293 palabras ante 984 de referencia, con 963 ediciones. El WER fue 97,87 % con la imagen original y 97,26 % con la imagen estática. Omitió los 16 valores numéricos y el marcador superficial en las 10 referencias negativas. En un diagnóstico adicional sobre 72 intervalos de 15 grabaciones de TRAIN histórico, temporalmente disjuntos de los 4.294 intervalos FIT y CAL de T52, omitió 55/55 valores. Esas 15 grabaciones ya figuraban en el ajuste o la calibración histórica. La reproducción de 41 clips de T83 coincidió en tokens y fin de secuencia en 82/82 salidas originales entre ambos decodificadores.

## Una obra externa con referencia editorial independiente

Se procesó la grabación de *¿Qué vas a llevar?*, de Pablo Bernasconi, producida por UNICEF y Videolibros enSeñas. Julia Fernanda Valmarrosa realizó la lectura en LSA y Soledad Villamil puso la voz española. El video de Educ.ar tiene 11.200 fotogramas a 30 Hz. Se eligió un tramo de 105 a 310 segundos en el cual un mismo recorte permite aislar a la lectora. Para definir las unidades se usaron el libro publicado, las páginas visibles y la narración. De 31 unidades consideradas se admitieron 29 de cinco páginas. El OCR corroboró 203/203 palabras editoriales y el reconocimiento de voz alineó 184/203. Las 29 unidades ocupan 94,63 segundos. Una reconstrucción desde los objetos fuente reprodujo el mismo manifiesto byte por byte. La alineación exacta de cada hecho con las señas sigue sin verificación lingüística independiente. [Ficha y licencia de Educ.ar](https://www.educ.ar/recursos/155191/que-vas-a-llevar-de-pablo-bernasconi-videolibro-en-lengua-de) · [Recibo de la reconstrucción](referencias/reference_replay_receipt.json)

Los modelos recibieron únicamente datos de pose y sus máscaras y tiempos. T52 generó desde secuencias preparadas de 48 pasos. Las ventanas provienen de la referencia y estarían ausentes en una cámara en vivo. Las cinco páginas corresponden a una grabación.

| Generación libre sobre 29 unidades | WER | CER | chrF++ | BLEU | BERTScore F1 |
|---|---:|---:|---:|---:|---:|
| 511204 original | 97,99 % | 83,57 % | 7,23 | 0,410 | 0,6681 |
| 511204 estático | 100,50 % | 84,55 % | 7,31 | 0,401 | 0,6565 |
| 511204 con geometría de otro tramo | 99,50 % | 85,27 % | 6,85 | 0,406 | 0,6706 |
| 511203 original | 155,78 % | 138,84 % | 6,90 | 0,281 | 0,6538 |

511204 emitió en 29/29 ocasiones, con ocho salidas distintas y 90 palabras. La referencia tiene 199 palabras según la tokenización de WER. Hubo 195 ediciones y cero frases exactas. Faltaron ambas cantidades explícitas superiores a uno y los tres marcadores superficiales negativos. Una de las referencias con negación es una pregunta sobre un casco. El conteo de marcadores por sí solo no distingue la intención de la pregunta.

La pequeña ventaja de WER del original frente al estático en esta obra fue sensible a la página. Al omitir una página por turno, la diferencia varió de −4,03 a +0,70 puntos porcentuales. En las tres grabaciones de DEV el original de 511204 obtuvo peor WER que el estático en el total y en los tres análisis que retiran una grabación. [Incertidumbre por fuente](mediciones/incertidumbre_T52.json)

Se fijaron ocho hechos antes de leer las hipótesis y se revisaron las frases en español con el modelo y la condición ocultos. Se aceptaron paráfrasis. Ambos modelos omitieron 8/8 hechos con geometría original, estática o de otro tramo. Entre ellos están la cantidad de hamburguesas, la distancia recorrida y a quién se invita a ayudar con una reparación. En tres de ocho salidas originales del 511203 también hubo una afirmación ajena al pasaje. Los fragmentos ininteligibles se excluyeron de ese último conteo. La revisión la realizó un único evaluador asistente sobre ocho hechos seleccionados intencionalmente. La conclusión se limita a sus referencias editoriales. Un selector que solo pueda elegir entre las dos frases generadas tampoco recupera ninguno de esos ocho hechos. [Rúbrica prefijada](RUBRICA_8_HECHOS.json) · [Conteos por condición](mediciones/ocho_hechos.json)

## Intervención de calibración

Se restó a los logits de cada factor la media del modelo en las 472 entradas originales de entrenamiento. El valor se fijó antes de puntuar la obra. Cada una de las dos opciones se puntuó por separado, sin información del otro clip. Por construcción esta resta deja igual el margen de asignación conjunta. La pregunta era si ayudaría a elegir la frase de cada clip.

| Medición sobre la obra | Individual | Recíproca |
|---|---:|---:|
| T116 original, 12 pares | 12/24 | 2/12 |
| T116 calibrado, mismos pares | 7/24 | 2/12 |
| Calibrado original, subconjunto de 11 pares con dos donantes distintos | 7/22 | 2/11 |
| Calibrado estático, mismos 11 | 8/22 | 0/11 |
| Calibrado con dos donantes equivocados de la misma página, mismos 11 | 14/22 | 5/11 |

El primer control asignaba a ambos lados el mismo donante en 11/12 pares, lo cual impide una elección recíproca correcta en esos pares. Antes de leer los resultados se registró un segundo control que exige dos donantes diferentes, fuera de ambos intervalos, en la misma página y con duraciones comparables. Se informan ambos. En dos de los 12 pares originales los textos distintos tenían la misma representación de T116. La calibración se descarta tanto por empeorar la elección individual como por perder frente al control de donantes distintos. Los resultados por página están disponibles. Las páginas son dependientes y una sola obra impide estimar la variación entre grabaciones. [Protocolo](PROTOCOLO_OBRA.json) · [Control adicional](CONTROL_DONANTE_DISTINTO.json) · [Resultados](mediciones/external_results.json)

En estos 24 clips, T116 acertó al menos un factor español de referencia en 4, 7 y 9 casos para Top-1, Top-3 y Top-5. Con la resta obtuvo 0, 0 y 3. La macro-F1 de factores al umbral cero pasó de 0,0076 a 0,1649 mientras las abstenciones por falta de factores sobre el umbral pasaron de 19 a cero. En LSA-T DEV, las cifras del modelo original fueron 33/58, 43/58, 50/58 y macro-F1 0,0185. Son métricas de factores españoles. Para estas tareas no hay clases de seña ni identidad validada de cada persona. [Desglose de factores con cobertura y precisión](mediciones/external_factor_metrics.json) · [Medición de DEV y controles](MEDICION_T116_29_PARES.json)

## Dónde falla la representación

Dos textos con el mismo vector de T116 reciben exactamente la misma puntuación para cualquier video. En 472 referencias reales de ajuste, los 76 cambios ensayados de un número escrito en cifras por otro de igual longitud dejaron idéntico el vector. También quedaron invisibles 11/53 eliminaciones de la palabra «no» y 4.562/5.341 intercambios de palabras adyacentes distintas. Estas son operaciones de diagnóstico sobre el español. Una parte de los textos editados puede ser agramatical.

Se hicieron nueve pruebas sobre paráfrasis propias de tres ejemplos de interrogativas en LSA glosados y traducidos por Sapei, Moretti y Ferreyra. El vocabulario T116 exacto distinguió 2/9. Colapsaron el cambio de día, el de mes, el del poseedor y los tres cambios de pregunta a declaración. Es una limitación del criterio de puntuación incluso con una cámara perfecta. Los videos académicos no se puntuaron. El tokenizador secuencial existente de T52 distinguió los nueve textos, aunque las pruebas de generación anteriores muestran que poder escribir una diferencia no asegura recuperarla de la imagen. [Publicación, ejemplos 15–17](https://doi.org/10.34096/sys.n45.14492) · [Comparación de representaciones](lectura/sequence_fidelity.json)

## Reproducción, recursos y continuidad

La selección y las 646 huellas de poses de T116 coincidieron con el historial. Las 472 admisiones, los 84 factores y los aciertos y empates por grabación en las siete condiciones históricas también coincidieron, incluidos los 34/47 conjuntos. La ejecución de Actions y una reproducción local devolvieron pesos idénticos entre sí, con SHA-256 `61ab7e4eb48b7465d0e08ef9bdc5e20b5531bedcdbc191954ddd8740d48376f6`. El histórico tenía otra huella. La igualdad de los conteos históricos no garantiza igualdad de predicciones individuales en todos los ejemplos. El paquete privado del propietario conserva las matrices, escala, proyección, vocabulario y centro de calibración de la réplica. [Ejecución pública](https://github.com/GatDeguin/repos_train/actions/runs/47580640498) · [Recibo de paridad](mediciones/replica_report.json)

La extracción de 205 segundos grabados tardó 125,94 s a 30 Hz (6.150 cuadros, manos visibles en 4.898), y 36,34 s a 8 Hz (1.640 muestras, manos visibles en 1.303). En el 511204 el tiempo local del decodificador con rasgos preparados fue 0,67 ms en la mediana y 0,89 ms en el percentil 95 de las 29 unidades originales. El experimento de Actions tardó 310,64 s en el script y registró un pico de 556.852 KiB. La espera por el final de la seña, la detección de límites, el tiempo de una cámara física y la latencia de extremo a extremo siguen sin medirse. [Extracción](mediciones/extraccion_rgb.json) · [Métricas de la obra](mediciones/medido_educar_T52.json)

Se corrigió la huella truncada de T123 leyendo las dos huellas directamente de su protocolo. La selección reparada reprodujo 271 clips TRAIN, 100 clips DEV y los 29 pares históricos. Esta comprobación de metadatos no volvió a entrenar T123. La V6.2 Windows UTF-8/Python 3.14 y el candidato RGB siguen disponibles para rollback y contraste léxico. Sus marcas históricas en señas aisladas son 218/256 frente a 227/256, y 100/128 frente a 107/128. Esas tareas no producen frases continuas, por lo que no se les asigna WER sobre la obra. La extracción anterior de 3.200 poses de LSA64 ya se había verificado en T102. [Corrección T123](https://github.com/GatDeguin/repos_train/commit/f22e1815627cc45f9ce5a7e0bb2037dfc70a8205) · [Comprobación de T123](mediciones/t123_metadata_preflight.json) · [Registro T102](https://github.com/GatDeguin/repos_train/blob/ca71366c8bce4d9fd5511255d7df911252e82336/research/T102_EVIDENCIA_20261204.json)

**Siguiente intervención.** Priorizar ejemplos en los que una anotación hecha desde la LSA identifique el intervalo de una cantidad, una negación con su alcance o un referente. Entrenar una correspondencia entre ese intervalo visual y el hecho en español, usando grabaciones separadas y alternativas plausibles de la misma grabación. Exigir que cada clip recupere su propio hecho y que se conserve al generar sin opciones. La reserva «Cuando se van al jardín» permanece cerrada después del fallo. Con los datos de esta ejecución, ni la calibración ensayada ni la elección entre estos dos decodificadores justifican pasar a cámara.

[Instrucciones de reproducción](REPRODUCIR.md) · [Huella de cada archivo del paquete público](SHA256SUMS)
