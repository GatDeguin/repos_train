# SLT-LSA V7 · ¿Se conserva el significado del mensaje?

**V7 combinada no supera a V6-B de manera fiable.** En la comparación principal de 78 clips de LSA-T, ninguna variante resolvió uno de los 39 contrastes estrictos. Con las tres mejoras, el F1 de contenido pasó de 48,21 % sobre las secuencias usadas para ajustar a 2,11 % en prueba. La generalización sigue siendo el problema principal. La salida automática permanece deshabilitada por defecto.

[Protocolo registrado antes de entrenar](https://github.com/GatDeguin/repos_train/blob/6937664ba7dd2a7fb6c94ca5eab886b22c689f2a/research/SLT_V7_PROTOCOL.md) · [Código evaluado](https://github.com/GatDeguin/repos_train/tree/7a9f44530ffd037789adfb508a6efbb0daf28e15/tools/slt_lsa) · [Reproducción](../tools/slt_lsa/README.md#slt-lsa-v7)

## Qué se entrenó

Se utilizaron los modelos originales V6-B y la versión con el ajuste de los dos signos de pregunta. Denominamos P a esta última. Es una referencia esencial porque cada V7 parte de P. La inicialización de V6 ya procedía de V5, con 6.744 clips. Se reutilizaron 360 de esos clips, organizados en 180 pares. Se ajustaron cinco variantes durante ocho épocas con las semillas 61201, 61202 y 61203, sin selección posterior. Cada variante tiene 108.585 parámetros en el módulo nuevo. El resto de los pesos se conservó bit a bit.

Se combinaron las trayectorias a 16 Hz de cara, cabeza, torso y manos con la representación multimodal previa. El módulo modela interacciones entre regiones y entre intervalos vecinos de 250 ms. Dos distribuciones de atención temporal condicionan la generación. No se entregan subtítulos, listas de candidatos, pares ni etiquetas para generar el texto de una entrada real. GNM permanece disponible en V6-C y está inactivo en V7 y V6-B.

| Variante | Señal de entrenamiento adicional a la traducción libre supervisada |
|---|---|
| 0 · Control | Ninguna. Mide el efecto de entrenar el módulo temporal. |
| N · Negación | Presencia de una marca y lemas del núcleo sintáctico al que está asociada. |
| Q · Interrogación | Presencia de pregunta, tipo interrogativo y lemas dentro de los signos. |
| D · Dependencia visual | Exigir mayor probabilidad para las palabras de contenido con el video correcto que con el del otro miembro del par, dado el mismo prefijo. |
| T · Conjunta | Las tres pérdidas adicionales. |

Las etiquetas se extrajeron del español con es_core_news_sm 3.8.0. Para N se identificó un núcleo en 67 de 90 clips negativos. Para Q se obtuvo contenido en 73 de 90 clips interrogativos. Los casos sin núcleo o contenido interpretable quedan fuera de esa pérdida específica. El marcador de V6 incluye «sin» y «nadie», entre otros. El criterio puede confundir usos discursivos y omitir negaciones indirectas. Un núcleo coincidente puede tener referentes distintos. Carecemos de anotaciones directas de la extensión temporal, el alcance completo y la función gramatical de las señas. No se puede presentar la atención temporal como una localización validada.

## Diseño y revisión de los datos

De los 774 MP4 y archivos de pose de esta ronda, 360 fueron para ajuste y 414 para evaluación. Los 16 reprocesados a partir de píxeles son un subconjunto de los 414. Los clips de desarrollo y prueba no se usaron para actualizar los pesos. Se generaron las predicciones antes de calcular sus métricas. Los paneles originales ya habían intervenido en el análisis de V6 y constituyen una comparación retrospectiva. Los dos paneles adicionales incluyen 214 clips que no pertenecen a esos paneles ni a las selecciones históricas especificadas. Comparten emisiones con otras evaluaciones. La independencia por señante es desconocida.

Se detectó material retransmitido entre emisiones con identificadores y archivos diferentes. El filtro fijado en el protocolo retira un par entero si alguno de sus lados comparte el texto normalizado o un tramo de ocho palabras con un subtítulo de los 6.744 ejemplos anteriores, o cae en los índices 259–369 de la emisión del 04/04/2021. Un texto reiterado no implica necesariamente video repetido. El filtro se aplica a todas las variantes por igual.

La búsqueda exploratoria por movimiento se hizo sobre 360 clips del ajuste frente a 414 de evaluación. Hubo ventanas de pose con movimiento válido en 346 y 409 clips respectivamente. Se verificaron en los MP4 los tres candidatos de mayor similitud. El clip histórico de prueba 90 tiene un tramo de 122 fotogramas alineados con un video de ajuste, con desfase de siete cuadros. La correlación media en el recorte central fue 0,9986 en color y 0,9867 en las diferencias temporales. El filtro ya había excluido el par. Un segundo barrido de los 163.073 fotogramas cruzó los 149.040 pares posibles. Se verificaron en color 291 desfases de 67 pares con movimiento similar en la región central. Sólo la copia ya identificada cumplió los umbrales de ese control. Ninguno de estos controles descarta repeticiones con recortes distintos, inversión, cambios de velocidad o videos de V5 fuera de los 360 disponibles.

| Panel | Clips sin filtrar | Con filtro | Grabaciones tras el filtro | Negaciones | Preguntas | Ambas |
|---|---:|---:|---:|---:|---:|---:|
| Desarrollo histórico | 96 | 92 | 7 | 23 | 23 | 0 |
| Prueba histórica, principal | 104 | 78 | 3 | 21 | 18 | 0 |
| Desarrollo adicional | 186 | 184 | 7 | 77 | 22 | 7 |
| Prueba adicional | 28 | 26 | 2 | 12 | 1 | 0 |

Las columnas de marcas se refieren a los clips filtrados. La fila de desarrollo adicional incluye siete ejemplos que cuentan para ambas marcas. Los pares son de la misma grabación y se eligieron por duración. No están anotados como pares mínimos lingüísticos. En prueba histórica, 66 de 78 clips proceden de la misma emisión. Las tres corridas sobre los mismos videos no constituyen tres muestras independientes.

## Resultados de la prueba principal

Medias de las tres semillas, en porcentajes. Un WER menor es mejor. Puede superar 100 por las palabras agregadas. El F1 de contenido excluye 18 palabras frecuentes del entrenamiento. El F1 de pregunta delimitada requiere apertura, al menos una palabra y cierre. El F1 de tipo y tema exige coincidencia del tipo de pregunta junto con un lema de contenido en esa misma pregunta.

| Modelo | F1 contenido | WER | F1 marca negativa | F1 núcleo negado | F1 pregunta delimitada | F1 tipo de pregunta | F1 tipo y tema |
|---|---:|---:|---:|---:|---:|---:|---:|
| V6-B | 1,82 | 102,03 | 43,41 | 1,39 | 0,00 | 0,00 | 0,00 |
| V6-B con signos, P | 2,19 | 101,21 | 43,53 | 1,45 | 24,53 | 6,06 | 0,00 |
| V7-0 | 1,93 | 103,21 | 36,50 | 0,00 | 24,68 | 9,09 | 0,00 |
| V7-N | 1,83 | 102,86 | 29,34 | 1,31 | 17,07 | 8,30 | 0,00 |
| V7-Q | 1,63 | 104,83 | 33,52 | 1,21 | 9,52 | 6,35 | 0,00 |
| V7-D | 1,80 | 102,03 | 37,95 | 1,26 | 28,90 | 14,13 | 0,00 |
| V7-T | 2,11 | 103,34 | 37,01 | 1,11 | 16,03 | 9,52 | 0,00 |

N perdió 7,16 puntos de F1 de marca frente al control 0. Q perdió 15,15 puntos en preguntas delimitadas. D elevó la diferencia entre el video real y el intercambio de 0,21 a 0,45 puntos, pero su F1 de contenido bajó de 1,93 % a 1,80 %. D registró el mejor F1 de pregunta delimitada, sin recuperar el tipo y tema de una sola pregunta. Estas medidas no justifican promover ninguna de las intervenciones.

En T, la marca negativa fue correcta en 12,33 de 21 casos y apareció indebidamente en 33,33 de los otros 57 en promedio. El análisis sintáctico reconoció un núcleo evaluable en 15 de las 21 referencias negativas. Hubo un único acierto de lema entre las tres corridas. En las 18 preguntas evaluables, T no conservó tipo y tema juntos en ninguna corrida.

El criterio estricto exige las marcas correctas en ambos lados, ausencia de otras marcas espurias, una pregunta delimitada si corresponde y al menos una palabra de contenido compartida por cada lado. Es una condición débil de fidelidad. En todas las variantes se registraron 0/39 pares y 0/78 coincidencias léxicas exactas por semilla. La comparación de los tres modelos B, P y T con semilla 61201 se sometió además a una revisión automática del español, a ciegas y con el orden aleatorio. Las 234 comparaciones se redujeron a 162 pares de textos únicos. Ninguna se clasificó como equivalente ni como conservación parcial de una relación sustantiva. Es una segunda lectura de textos sin acceso a los videos y no sustituye el juicio de señantes.

Un análisis de cobertura posterior a la evaluación ofrece una pista sobre la generalización. De los 15 lemas distintos anotados automáticamente como núcleos negados en la prueba, sólo dos habían recibido esa supervisión en los 360 ejemplos de ajuste. De las 59 combinaciones de clase interrogativa y lema en la prueba, sólo tres habían aparecido juntas en el ajuste. Es una comparación de etiquetas, no del vocabulario total ni de lo que V5 pudo haber aprendido. Esta escasez limita la interpretación del resultado y no establece por sí misma la causa del error.

El tipo de pregunta se aproxima por una palabra interrogativa en español. Los cinco tipos identificados en la prueba tuvieron al menos un ejemplo de ajuste. La escasez se concentra en el contenido asociado a esos tipos. La categoría residual incluye preguntas de sí o no, alternativas y otros enunciados sin término identificado. Los aciertos de esta categoría tienen poco valor sin la recuperación del contenido.

## Casos para revisar en el visor

Los números de clip conservan el índice histórico, incluso con el filtro activado.

- Prueba, clip 14, semilla 61201. A «¿quiénes participan del proyecto?» B, P y T responden «no hay una conexión». Se pierde la pregunta y se añade una negación.
- Prueba, clip 16, semilla 61203. Ante la pregunta sobre aire acondicionado o placas eléctricas, T genera «¿en la segunda dosis de la pandemia?». Se recuperan los signos y cambia el tema.
- Prueba, clip 76, semilla 61202. Una referencia sobre el desconocimiento de la ESI contiene «muchos no saben». T dice «no sabemos que no solo en la calle». El lema saber coincide, pero se perdió el sujeto y el contenido. Este es el único acierto de núcleo en T.

## Dependencia visual y réplica

| Panel filtrado | B | P | Control 0 | T real | T intercambiado | T intercambiado a igual duración | T en orden inverso |
|---|---:|---:|---:|---:|---:|---:|---:|
| Desarrollo | 0,93 | 1,42 | 1,41 | 1,67 | 1,65 | 1,30 | 1,38 |
| Prueba | 1,82 | 2,19 | 1,93 | 2,11 | 1,35 | 1,28 | 2,16 |
| Desarrollo adicional | 1,87 | 1,86 | 1,80 | 1,80 | 1,30 | 1,25 | 1,63 |
| Prueba adicional | 2,79 | 2,96 | 3,93 | 3,05 | 2,00 | 1,71 | 3,17 |

Todos los valores son F1 de contenido en porcentaje. Con señal anulada, T dio 0 % en todos los paneles. La caída frente al intercambio indica cierta sensibilidad visual. En la prueba principal, la diferencia real menos intercambio fue de 0,76 puntos para T y 1,13 para P. Invertir los intervalos ya codificados no perjudicó a T en las dos pruebas. Las representaciones dentro de cada intervalo y la información temporal previa de SHuBERT se conservan al invertirlos. Este control no equivale a invertir los fotogramas originales.

En los 104 clips históricos sin filtrar, T dio 3,00 % de contenido y superó dos pares en la primera corrida y ninguno en las otras dos. Ambos pares fueron retirados por el filtro previo. En los 26 clips nuevos de prueba tampoco se resolvió un solo par. Sólo hay una pregunta en esta última muestra. En desarrollo adicional, T resolvió un par en una de las tres corridas. En ese caso, una referencia sobre el derecho a conservar el celular se convirtió en una frase sobre pagar en la calle. El criterio estricto aún puede premiar coincidencias incidentales.

Como comprobación exploratoria, se promedió el F1 de contenido por par a través de las semillas. Frente a P, la versión T mejoró en 11 pares de la prueba histórica filtrada, empeoró en 5 y empató en 23. Al retirar un par por vez, la diferencia media entre T y P varió de −0,19 a +0,19 puntos porcentuales. El signo de esa diferencia depende de pocos ejemplos. Este intervalo es de sensibilidad y no de confianza.

Al excluir la emisión dominante quedan sólo 12 casos de prueba histórica. Su F1 de contenido fue de 3,96 % para T y 3,92 % para P. Tampoco hubo pares estrictos. El control de 16 MP4 reprocesados mediante seguimiento de MediaPipe dio 1,92 % para T y 2,93 % para P. Se incluyeron en esa sensibilidad dos casos por debajo del umbral operativo. La interfaz de cámara se comprobó con un archivo MP4 y con la abstención activada y desactivada. No se utilizó una webcam física.

## Reproducibilidad y decisión

Se reprodujeron 9.030 textos con el orden de entrada invertido y lotes de siete en lugar de doce. El auditor independiente verificó 945 series de métricas básicas con los archivos y sus huellas. Son nueve vistas de los datos, 21 modelos y cinco condiciones por modelo. El visor se cotejó con 45.150 salidas almacenadas, incluidas las permutaciones. La auditoría independiente no vuelve a estimar las dependencias sintácticas de spaCy. Se ejecutaron 205 pruebas de software.

La diferencia entre el ajuste y los videos reservados es amplia. T resolvió en promedio 55,67 de 180 pares de ajuste. El control 0 resolvió 64,67. En prueba filtrada ambos quedaron en cero. Mantener V6-B y P como referencias de investigación y abstenerse en la interfaz de uso. El próximo experimento debería usar contrastes grabados específicamente y revisados en LSA, con la misma acción y diferentes referentes, polaridad y tipo de pregunta, además de una segunda grabación y personas ausentes del entrenamiento. Incluir evidencia de qué se negó o preguntó en cada caso y revisar la traducción a ciegas antes de considerar un cambio de modelo.
