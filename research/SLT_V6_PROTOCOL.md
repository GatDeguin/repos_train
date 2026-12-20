# SLT-LSA V6 · Prueba de señales faciales en LSA continua

## Decisión antes de puntuar

El objetivo es comprobar si el movimiento facial aporta evidencia para preservar la negación, la forma interrogativa y el contenido en traducciones libres. Una puntuación auxiliar correcta por sí sola no valida la traducción. El generador sigue en modo experimental.

## Comparación

Se parte del adaptador units5 ajustado con 6.744 secuencias, con el mismo vocabulario de palabras en las tres variantes. Se agregan los símbolos de apertura y cierre de pregunta. Se ajustan una vez más el traductor y dos salidas auxiliares de presencia, con 360 clips y las mismas parejas, objetivos y orden de lotes para cada semilla. Los extractores visuales permanecen congelados.

- A usa la representación de V5, incluidas las señales de SHuBERT.
- B agrega movimiento facial con dirección y conserva la secuencia de las cuatro observaciones de 16 Hz de cada intervalo de 250 ms.
- C agrega a B las trayectorias de 729 puntos de GNM Prediction. Se usará GLR v4 EDGE_XXS en LiteRT, con una observación cada dos muestras de pose, ponderación por incertidumbre y máscara de ausencia. Las regiones se recortan en los MP4 originales a partir del rostro de las poses sincronizadas. Se evalúa la contribución incremental del detector 2D. No se reconstruye una malla 3D.

Se harán doce épocas de ajuste por variante, con las semillas 61201, 61202 y 61203. Se evaluará la última época de cada corrida. Las estadísticas principales serán promedios entre semillas y se mantendrán disponibles los resultados individuales. No se elegirá una semilla según el panel de prueba.

## Datos y contraste

Se usa el CSV de GloSL fijado en el catálogo. Las particiones están separadas por grabación. Se omiten los clips de las rondas de evaluación anteriores según los filtros de v6_data y la reserva histórica de agua. Las grabaciones pueden haber aportado otros fragmentos a trabajos pasados. No se certifica independencia de señantes.

Cada par incluye un clip con un único tipo de marcador textual y uno sin ninguno de ambos de la misma grabación, elegido por proximidad de duración sin reemplazo. Se exigen dos o más palabras y al menos 1,2 segundos. Se excluyen los casos con ambos tipos de marca en esta comparación. La distribución enriquecida no estima la prevalencia natural.

| Panel | Duración máxima | Clips | Grabaciones | Pares de negación | Pares de pregunta |
|---|---:|---:|---:|---:|---:|
| Ajuste | 6,5 s | 360 | 45 | 90 | 90 |
| Desarrollo | 9 s | 96 | 7 | 24 | 24 |
| Prueba | 14 s | 104 | 3 | 32 | 20 |

El desarrollo se usará como réplica sin selección de hiperparámetros. Una sola grabación aporta 92 de los 104 clips de prueba. Se desglosarán los resultados por grabación. Las huellas SHA-256 de las claves concatenadas en orden son las siguientes.

- Ajuste `399dbe1b30c504e800139803d3b031784fe86aefaeee78551fb224a19de4313a`
- Desarrollo `1d185bd5e3e881dd220842ea6088f814cbee7f4080931f30395a9702a7b37417`
- Prueba `b2f2bffb2b5e32d91a0e49ee6651158e59bb07aad8f8fa7c5170859d1a511b44`

## Criterios

Se registra el texto generado antes de incorporar las referencias a la puntuación. Se usa el inventario de negación de V5 y la presencia de ¿ o ? para interrogación. Son aproximaciones de los subtítulos. Se distinguirán las dos marcas correctamente emparejadas en la salida de los signos incompletos. En cada caso se informarán omisiones, adiciones y aciertos en ambos lados de cada par. Se exigirá además una coincidencia léxica de contenido por lado en una prueba más estricta. Se excluirán de ese cómputo las palabras frecuentes de V5 y las marcas de negación e interrogación. El significado, el alcance y la intención requieren evaluación independiente en LSA.

Se medirán F1 léxico completo y sin palabras frecuentes de TRAIN, WER, coincidencia exacta, preferencia de los clasificadores auxiliares por el lado positivo y controles por duración. Se intercambiarán las salidas visuales completas dentro del par. En C se anulará o intercambiará solo la trayectoria adicional de GNM manteniendo el resto del clip fijo. Se incluirá un control de señal vacía. Para atribuir una mejora a GNM interesa que C supere a B, conserve mejor el contenido y pierda la ventaja al cruzar la señal, con resultados consistentes en ambos paneles. Ninguna métrica de detección basta para afirmar comprensión.
