# SLT-LSA V12.1 · ¿El video permite recuperar quién hace qué y qué se niega?

**21 de diciembre de 2026.** En el panel histórico de 78 clips de LSA continua, la variante A no recuperó ninguna de las 184 relaciones de referencia. El resultado fue el mismo con las poses del proveedor y al volver a procesar los MP4. La cámara experimental continúa sin emitir subtítulos. No hubo evaluación humana ni se abrió una prueba independiente.

V12 interviene antes del generador de [V11.3](SLT_V11_RESULTS.md). Una relación exige que la palabra, su función y la palabra de la que depende coincidan en el mismo clip. Se cuentan las repeticiones. Las referencias provienen de un análisis automático del subtítulo en español. Pueden incluir ambigüedades, errores de sincronización o de análisis, y no describen necesariamente la estructura de LSA. Una paráfrasis válida podría recibir cero. El F1 de relaciones no mide la calidad de una traducción.

## La comparación más exigente

En TRAIN encontramos bloques de hasta 48 subtítulos consecutivos repetidos en emisiones distintas. En los 263 pares de clips de los 23 tramos identificados, la mediana de similitud coseno de las trayectorias centradas de muñecas del esqueleto corporal fue 0,488 frente a −0,022 al desplazar un clip el segundo tramo. Los pares pueden compartir clips. Esto sugiere reutilización parcial. No certifica la identidad de las grabaciones o de quienes señan.

Se fijó una [auditoría adicional](SLT_V12_COMPONENTS.md) después de observar la repetición. Se agruparon las emisiones conectadas por tres o más subtítulos consecutivos iguales. Los 45 grupos, incluidos 43 de una sola emisión, quedaron íntegros en cada uno de los cinco pliegues nuevos. Se recalcularon inventario, normalización, vecinos y pesos sin los grupos apartados. Las tres variantes recibieron la misma longitud predicha por clip, 97.765 palabras en total. Se contaron 15.978 relaciones en 6.744 clips de 50 emisiones.

| Reajuste V12.1 | Aciertos | Propuestas de relación | F1 | Precisión de palabras | Negaciones falsas | Preguntas falsas |
|---|---:|---:|---:|---:|---:|---:|
| V11 | 88 | 3.495 | 0,904 % | 27,28 % | 1.866 | 827 |
| A, relación conjunta | 239 | 19.262 | 1,356 % | 25,19 % | 3.494 | 1.665 |
| C, acuerdo entre emisiones | 160 | 6.063 | 1,452 % | 26,94 % | 1.894 | 911 |

Los falsos positivos cuentan clips con marca que falta en la referencia, incluso si no se enlazó la palabra a su núcleo. En preguntas incluyen la raíz interrogativa. En cambio, para acertar la relación se exige el vínculo exacto. V11 acertó 0 de 1.063 negaciones y 5 de 352 interrogativas, A acertó 6 y 10, y C acertó 1 y 17. C añadió 28 falsas negaciones y 84 falsas preguntas frente a V11. Ninguna variante superó las condiciones de avance.

Al excluir de la evaluación textos completos o grupos de cinco palabras ya presentes en el ajuste, quedan 5.763 clips con 13.617 relaciones. V11 recupera 17, A recupera 77 y C recupera 39. C acierta 1 de 960 negaciones y 8 de 295 interrogativas en este subconjunto. Los métodos se benefician de contenido recurrente. Cambiar la partición también cambia el vocabulario y las condiciones de ajuste, por lo que la pérdida no se atribuye en su totalidad a la repetición.

El incremento de F1 frente a V11 es de 0,453 puntos para A, intervalo del 95 % de 0,265 a 0,604, y 0,548 puntos para C, intervalo de 0,420 a 0,675. Se remuestrearon 45 grupos completos 5.000 veces con semilla 12000. C supera los controles de disponibilidad y permutación, con 109 y 93 aciertos. Al intercambiar la salida entre clips de duración similar de la misma emisión, C pasa de 158 a 23 aciertos en 3.272 pares. Esto mide correspondencia entre video y referencia. El banco sigue siendo exploratorio y no certifica generalización por señante.

## Pliegues originales y controles

El [protocolo de A y B](SLT_V12_PROTOCOL.md), la [corrección C y ampliación de B](SLT_V12_PRECISION.md) y la [prueba de composición D](SLT_V12_COMPOSE.md) se fijaron antes de sus respectivos ajustes. Los ensayos posteriores se diseñaron con conocimiento de los anteriores. Estos pliegues forman parte de TRAIN. Las cinco divisiones iniciales mantienen cada emisión en un único pliegue. Se igualaron las 98.180 palabras predichas por V11 en A, B ampliada y C, también en sus controles. La longitud predicha conserva información visual aun en el control vacío.

| Modelo | Aciertos de 15.978 | F1 | Aciertos sin coincidencias de 13.007 | Falsas negaciones | Falsas preguntas |
|---|---:|---:|---:|---:|---:|
| V11 reajustado | 103 | 1,061 % | 18 | 1.832 | 842 |
| A | 341 | 1,935 % | 82 | 3.524 | 1.682 |
| B ampliada | 382 | 2,159 % | 83 | 3.259 | 1.527 |
| C | 227 | 2,057 % | 41 | 1.857 | 918 |

A supera la selección de pares sin puntaje conjunto, 202 aciertos, y los controles de frecuencia, disponibilidad y permutación, 58, 102 y 46. Su precisión de palabras cae del 27,58 % al 25,46 %. Reservar una sola pareja si hay acuerdo de vecinos de al menos dos emisiones lleva la precisión de relaciones del 1,77 % de A al 3,73 % de C frente al 3,00 % de V11. De los 227 aciertos de C, 186 provienen de los 1.281 clips excluidos por coincidencia textual. El control con vecinos por disponibilidad acierta 146 y el de etiquetas permutadas, 103.

### B y el orden temporal

La prueba inicial en 1.440 clips dio 35 aciertos de 3.432 con ventanas frente a 38 sin ellas. La diferencia de F1 fue −0,083 puntos, con intervalo de −0,309 a 0,159. Para la ampliación se recuperaron las 6.744 poses originales verificadas. Coincidieron exactamente 6.737 tensores con la lectura histórica. En los otros siete, la máxima diferencia en las 865 características fue 0,00004945. Las 102 columnas de disponibilidad coincidieron en todos los clips y el detector congelado dio las mismas listas en TRAIN. Se verificaron por otra ruta los indicadores de observación de las diez discrepancias iniciales. V11 no conserva una copia separada de cada máscara histórica. La causa de las diferencias numéricas está abierta.

Se usó la misma lectura nueva para todos los brazos de la ampliación. Se procesaron 252.918 ventanas en 1.035.430 muestras a 16 Hz. Cada pliegue aprendió tres diccionarios de 128 centros sobre ventanas de nueve muestras con paso cuatro. Las semillas 1201, 1202 y 1203 recuperaron 359, 364 y 361 enlaces. Se promediaron las respuestas antes de decidir.

| Entrada de B ampliada | Relaciones acertadas |
|---|---:|
| Original | 382 |
| Vacía | 39 |
| Estática | 134 |
| Cuadros mezclados | 99 |
| Tiempo invertido | 204 |
| Sin manos | 115 |
| Sin cara | 88 |

El sistema responde a cambios de la señal. El aporte específico de las ventanas frente a A fue de 0,224 puntos de F1, con intervalo de −0,0016 a 0,4725 al remuestrear emisiones. Mejoró en 24 emisiones, empeoró en 25 y empató en una. La diferencia se reduce a un solo acierto tras excluir coincidencias de texto. El intervalo incluye cero y el ensayo inicial tampoco favoreció las ventanas. No se seleccionó una semilla ni se trasladó este resultado a V12.1.

### D y las relaciones inéditas

Sólo 1.863 de las 15.978 referencias tenían una columna directa de pareja en A. Los 341 aciertos de A y los 227 de C estaban entre ellas. D aprendió los dos extremos por separado y propuso una combinación ausente del ajuste por función. De las 12.352 relaciones no vistas, 2.627 eran representables con ese inventario. En 33.720 propuestas se acertaron dos en dos emisiones, ninguna negativa. Hubo tres aciertos con etiquetas permutadas, uno con disponibilidad y cero con frecuencia. Intercambiar el núcleo redujo los aciertos de dos a uno en los pares emparejados. El intervalo de diferencia de aciertos frente a disponibilidad fue de −2 a 4. El experimento termina sin evidencia de composición de relaciones nuevas.

## Volver al video real

Los 78 MP4 históricos y sus 78 archivos de poses se verificaron y procesaron como dos lecturas de los mismos 39 pares. Se excluyeron del ajuste por emisión. El detector de V11 reprodujo las salidas previas de cada ruta. La inferencia de A recibió las secuencias visuales sin referencia, nombre, compañero ni longitud textual. Sólo 53 clips y 18 pares completos tuvieron suficiente seguimiento de manos. Para el diagnóstico sin filtro se puntuaron todos los clips.

A produjo 202 enlaces con poses del proveedor y 204 desde MP4. Ninguno de los dos recorridos acertó una de las 184 relaciones, incluidas 26 negativas y 13 interrogativas. V11 tampoco acertó. Sólo 65 de las 184 relaciones tenían ambas palabras en el vocabulario y 23 disponían de columna conjunta. Las listas de eventos de A coincidieron entre rutas en 22 de 78 clips. La coincidencia de longitudes fue de 51 de 78. El fracaso incluye una limitación de vocabulario y persiste incluso para las relaciones representables.

## Decisión y evidencia pendiente

Se mantiene congelado el generador de español. A falló el requisito previo y no corresponde atribuir una variación de WER ni comparar frases nuevas con V6-B, V7 o V8. Las pruebas de archivo y la simulación de ventanas de la cámara verifican la interfaz experimental. No se demostró traducción en vivo. No se habilita validación humana.

El siguiente ensayo debe separar la detección visual de un cambio de polaridad o interrogación de la coincidencia literal de dos palabras. Primero hay que determinar si existen suficientes contrastes de contenido comparable, visibles y de procedencia separada. Cualquier mejora debe mantenerse sin repeticiones, sin agravar los falsos positivos y con controles que destruyan la información pertinente. Para demostrar comprensión sigue haciendo falta una frase generada desde una grabación autorizada e independiente que conserve el cambio de sentido.

La [guía de reproducción](../tools/slt_lsa/README.md#slt-lsa-v12) describe los comandos. La entrega privada conserva pesos de inferencia, registros por clip, controles y recuentos independientes.

## Control posterior de las referencias interrogativas

La búsqueda exploratoria del siguiente contraste detectó un desacuerdo entre puntuación y etiquetas. De 610 clips de TRAIN con ambos signos de interrogación, 56 quedaron sin la función interrogativa en los eventos congelados. V11 asigna esta función a ciertas palabras interrogativas o a una raíz sintáctica dentro de la pregunta. Ese criterio puede omitir preguntas insertadas dentro de otra enunciación. Los signos del subtítulo tampoco certifican por sí solos lo que se ve en LSA.

Sin modificar pesos, predicciones ni el resultado primario, se volvió a medir presencia de pregunta usando ambos signos como referencia de clip. En V12.1 los falsos positivos de V11, A y C pasaron respectivamente de 827, 1.665 y 911 a 822, 1.650 y 905. C agregó 83 frente a V11 según este criterio y 84 con el original. La decisión se mantiene. Los 352 vínculos interrogativos evaluados arriba son una tarea más restringida que detectar cualquier pregunta.

Como búsqueda de candidatos se exigió conservar la función y la palabra de un participante enlazado al núcleo de interés, con cambio de la marca objetivo y estabilidad de la otra marca. Dentro de una misma emisión quedaron 14 combinaciones de negación y 9 de interrogación. Al exigir duración dentro del 10 %, visibilidad media mínima de manos de 12,5 % y de cara de 50 % en cada clip, y ausencia de repeticiones textuales con el ajuste, quedó una por categoría. La de negación cambia también los protagonistas. La de interrogación contiene preguntas en ambas referencias. Ninguna permite aislar el cambio buscado. Esta búsqueda se limita a formas literales y etiquetas automáticas. No descarta que haya otras formulaciones válidas en el corpus.
