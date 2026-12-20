# SLT-LSA · Trayectorias y contraste entre mensajes

19 de diciembre de 2026 · [Uso y reproducción](../tools/slt_lsa/README.md) · [Experimento anterior](SLT_MULTIMODAL_RESULTS.md)

**Decisión. Mantener los subtítulos experimentales desactivados por defecto.** En 120 clips de prueba con referencias completas ausentes del entrenamiento, las tres variantes nuevas y el modelo anterior consiguieron cero coincidencias exactas. El modelo de contraste omitió todos los marcadores de negación evaluados y falló en todas las referencias con cifras. La coincidencia textual puede rechazar paráfrasis válidas. No hay validación humana de equivalencia ni evidencia suficiente de comprensión de LSA continua.

## Diseño y alcance

Se usaron los mismos 938 ejemplos de 50 grabaciones TRAIN, con 598 de video y pose y 340 de pose sola. Las tres variantes se ajustaron desde cero sobre los codificadores visuales congelados. Cada adaptador declara 999.296 parámetros, incluidos los de la rama de video inactiva en el control de solo puntos. Las tres corridas utilizaron 40 épocas, semilla 191227, lotes de hasta 32 y AdamW. El modelo anterior usó 24 épocas, otro tokenizador y otra arquitectura. La diferencia frente a él combina varios cambios.

- **Trayectorias.** La entrada reúne postura, desplazamiento, apertura de dedos, distancias y posiciones relativas a la cabeza y a la otra mano. Se resumen 20 intervalos ordenados. Se agregan los descriptores temporales de video, excepto en el control de solo puntos. Una red convolucional estima contexto y presencia de subpalabras. Una GRU con atención genera texto libre en minúsculas. El vocabulario BPE de 1.152 piezas se aprende de TRAIN. No hay selector de frases ni plantillas por palabra.
- **Cierre.** Una regresión regularizada estima el logaritmo de la longitud desde el estado visual de TRAIN. Se penaliza la repetición de trigramas y se eleva la probabilidad de cierre al exceder la longitud estimada. Se probaron en desarrollo pendientes 2, 5, 9 y 15 con sesgo 0 y 0,75. Se eligió 9 sin sesgo por el mayor F1 entre las variantes sin cortes al alcanzar el límite de 96 piezas. Los cortes en desarrollo bajaron de 13 a 0 con el modelo de trayectorias. Los aciertos en los dos marcadores bajaron de 13 a 12 sobre 17.
- **Contraste.** Tras ver la primera reserva, se entrenó una variante con pérdida adicional de margen de 0,35 nats por subpalabra y peso 0,65. Se contrasta el mismo subtítulo con otra secuencia TRAIN de igual grabación y disponibilidad de video, entre cinco alternativas próximas en duración con texto diferente. Las filas sin alternativa se excluyen de esa pérdida. El decodificador conserva la generación libre.
- **Verificación.** Se cotejaron 1.268 identificadores y hashes de pose y 928 hashes de video distintos entre ajuste, desarrollo, panel histórico, reservas y San Juan. Esto no descarta escenas parecidas ni personas compartidas. Se guardaron las salidas libres antes de puntuarlas. El reentrenamiento local de trayectorias produjo el mismo SHA-256 de pesos. Las tres variantes reprodujeron las 60 salidas del panel emparejado al procesarlas individualmente en orden inverso de lote.

## Rendimiento

El F1 medio evalúa coincidencia de palabras con multiplicidad. La WER mide inserciones, omisiones y sustituciones divididas por la longitud total de referencia. Una WER superior al 100 % es posible. Se ignoran puntuación y mayúsculas para las coincidencias exactas.

| Modelo de contraste | Clips | Exactas | F1 | WER |
|---|---:|---:|---:|---:|
| Ajuste | 938 | 512 | 76,98 % | 56,44 % |
| Desarrollo | 121 | 8 | 27,14 % | 101,26 % |
| Panel histórico | 86 | 4 | 23,17 % | 107,01 % |
| Primera reserva | 60 | 0 | 10,41 % | 102,39 % |
| Reserva emparejada | 60 | 0 | 11,15 % | 103,98 % |
| San Juan | 3 | 0 | 4,27 % | 97,33 % |
| MP4 históricos con MediaPipe | 15 | 2 | 35,67 % | 105,32 % |

Las cuatro coincidencias del panel histórico ya existían en TRAIN y se mantuvieron con la secuencia invertida. Dos tenían varias palabras, frente a cero en el modelo anterior. Los 15 MP4 forman parte de los 86 casos y se eligieron por contener uno de dos marcadores. San Juan es una grabación oficial TRAIN fuera de todos estos ajustes, analizada por separado. La ruta de video local se probó sin cámara física.

El primer grupo adicional se eligió por orden de hash con 12 clips por cada una de las cinco grabaciones TEST, excluidos el panel histórico y los diez archivos de Agua. El segundo utilizó otros 12 clips por grabación en seis pares cercanos en duración, con diferencia máxima observada de 9,1 %. Las referencias se usaron para excluir el conjunto histórico conforme al protocolo previo. No se buscó un contenido particular entre los restantes. Los 120 clips provienen de las mismas cinco grabaciones y 118 tienen referencias de varias palabras. Los 60 del segundo grupo constituyen la prueba principal de la variante de contraste. La unión es descriptiva.

| 120 clips adicionales | F1 | WER | «Gracias» o «chau» añadidos | Negaciones omitidas | Negaciones añadidas | Cifras erradas | Cifras añadidas |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fusión anterior | 9,30 % | 106,93 % | 24 | 18 | 3 | 21 | 7 |
| Trayectorias | 10,29 % | 104,95 % | 6 | 14 | 12 | 21 | 14 |
| Contraste | 10,78 % | 103,16 % | 14 | 18 | 9 | 21 | 11 |
| Solo puntos | 11,53 % | 99,15 % | 20 | 17 | 6 | 20 | 10 |

Había 118 casos sin los dos marcadores, 18 referencias con alguna palabra de negación y 21 con dígitos. La detección compara presencia de palabras y secuencias de dígitos. No determina el alcance gramatical de una negación. Los errores añadidos cuentan casos sin esos elementos en la referencia. El mejor F1 se obtuvo sin la rama de video. No se demostró una ventaja general del RGB.

## Contraste visual

Primero se midió generación libre. En un diagnóstico separado se comparó la suma de los costos medios por subpalabra de la asignación correcta de los dos subtítulos y de la cruzada, condicionando cada paso al prefijo de referencia. Los puntajes se tomaron del decodificador sin las correcciones de cierre de la generación. El costo por texto se calcula dentro de cada modelo. No se comparan probabilidades absolutas de tokenizadores distintos.

| Asignaciones correctas de 30 pares nuevos | Original | 96 pasos | Fijo | Inverso | Blanco |
|---|---:|---:|---:|---:|---:|
| Fusión anterior | 18 | 18 | 21 | 15 | 0 |
| Trayectorias | 16 | 18 | 16 | 20 | 0 |
| Contraste | 16 | 18 | 17 | 26 | 0 |
| Solo puntos | 19 | 21 | 18 | 20 | 0 |
| Máscaras y duración | 15 | 13 | 4 | 14 | 0 |

Fijo, inverso y blanco parten de las secuencias a 96 pasos. En blanco hubo 30 empates en cada modelo. En los otros controles también pueden existir empates. Con el modelo de contraste, la comparación por F1 de los textos generados a 96 pasos favoreció la asignación correcta en 15 pares, la cruzada en 13 y empató en 2. Al repetir el diagnóstico con los primeros 60 clips, emparejando duraciones contiguas dentro de cada grabación sin descartar pares, el modelo con contraste dio 20 aciertos normales a 96 pasos, 19 fijos y 16 invertidos. El aumento con inversión no se reprodujo.

En 20 pares históricos con reutilización de clips, la sustitución artificial de manos y brazos produjo cero inversiones correctas en ambas direcciones con las dos variantes multimodales y una con la de solo puntos. El criterio detecta solo las palabras «gracias» y «chau». Incluso el caso positivo añadió un término de despedida fuera de esos marcadores. No constituye una prueba de significado. No se han verificado límites de frase en conversación espontánea, generalización a señantes nuevos, fidelidad de referentes o utilidad para interpretación en vivo.
