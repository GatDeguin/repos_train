# SLT-LSA V7 · Protocolo previo al entrenamiento

¿Mejora la traducción libre al aprender qué se niega, qué se pregunta y qué palabras dependen de la secuencia visual? Una clasificación auxiliar acertada no cuenta como traducción.

## Referencias y controles

- Se conservan los tres V6-B históricos (B) y sus tres versiones con ajuste de ¿ y ? (P). Cada versión V7 parte de P de la misma semilla. V7-0 controla el efecto de la adaptación adicional. N, Q y D añaden una intervención cada una. T reúne las tres. Se entrena cada variante durante 8 épocas con los mismos 180 pares, inicialización y orden por semilla 61201, 61202 y 61203. Se evalúa la última época. Se mantienen fijos los extractores y el núcleo de V6-B.
- N utiliza atención temporal y supervisión auxiliar del marcador y el núcleo sintáctico asociado a la negación. Q aprende el tipo de interrogación y el contenido interrogado considerando el movimiento coordinado de cara, cabeza, cuerpo y manos en el tiempo. D compara la probabilidad de palabras de contenido con el video correcto y con el del otro integrante del par. El control y las variantes comparten arquitectura. Ninguna recibe subtítulos, duración del subtítulo, ID, etiquetas o candidatos de texto en inferencia. Ninguna regla escribe las palabras ni la puntuación.
- Se obtienen etiquetas débiles de los subtítulos en español mediante es_core_news_sm 3.8.0 y los marcadores de V6. Se evalúan por separado marca negativa, núcleo negado coincidente por lema, pregunta delimitada, tipo interrogativo y coincidencia de tipo con contenido dentro de la pregunta. Los últimos dos criterios de contenido específico son aproximaciones lingüísticas. No hay alineaciones temporales de referencia en LSA ni validación humana independiente.

## Datos

Se repiten desarrollo (96) y prueba (104), ya conocidos. Los 16 reprocesados desde los MP4 son una sensibilidad. La comparación principal utiliza la prueba histórica filtrada para retirar retransmisiones. Se informan también las cohortes originales. El filtro se fija antes de evaluar V7. Se excluyen ambos lados si alguno comparte un subtítulo normalizado o una secuencia de ocho palabras con una referencia de las 6.744 de entrenamiento, o pertenece al tramo repetido de 04042021, índices 259–369 inclusive. Se informará cualquier coincidencia visual adicional. La coincidencia textual es un filtro prudente y no demuestra copia de video.

Se reservan además dos paneles de clips nuevos según v7_panel. No se ajusta el modelo sobre ellos. Las grabaciones ya han aportado otros clips a evaluaciones anteriores. Se mantienen separadas las dos particiones oficiales.

| Panel nuevo | Clips antes de filtrar | SHA-256 de claves concatenadas |
|---|---:|---|
| Desarrollo | 186 | e9bb45c396cf899a1ac50cb09c4f84447781242e0fe5ffe1d4dc9b9e21a7d9cc |
| Prueba | 28 | 079b7863e2e27d8a5ae001dcc4b85c3381493811109146a34014b0dbac974b54 |

Las parejas comparten grabación y se eligen por cercanía de duración. En la nueva réplica hay preguntas con negación, diferencias de duración y un solo interrogativo en prueba. No se presupone independencia de señantes.

## Decisión

Se generan primero las hipótesis y controles, luego se puntúan. Se comparan promedios de las tres semillas, resultados individuales y sensibilidad a la grabación. Se conservan F1 léxico sin frecuentes, WER, coincidencias exactas, F1 de marcas y pares estrictos de V6. En los pares mixtos se reporta además cuántos pares distintos pasan todas sus marcas. La dependencia visual requiere ventaja de contenido de la entrada real frente a intercambio y a señal anulada. Se comprueba también alterando el orden temporal.

Para atribuir una mejora a cada objetivo se compara su variante individual con 0 y se informa T frente a 0, B y P. Para promover T se requieren más pares estrictos y mejor F1 de contenido que ambas referencias sin empeorar WER ni el contenido específico negativo e interrogativo, ventaja frente a los controles visuales y réplica en clips nuevos. No se considerarán las semillas como observaciones independientes ni un acierto de forma como prueba de comprensión. Se mantiene la abstención si la evidencia es insuficiente.
