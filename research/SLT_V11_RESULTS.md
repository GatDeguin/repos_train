# SLT-LSA V11 · Qué se conserva al pasar del video al español

**21 de diciembre de 2026. Decisión de investigación.** Mantener la abstención. En los 78 videos de la prueba principal, ninguno de los 39 pares conservó el cambio de significado según el evaluador automático. En la reserva V8 ocurrió lo mismo con los 32 pares. Recalcular las poses desde los 78 MP4 y sustituir el modelo de dependencias tampoco recuperó un contraste. No se habilitó validación con personas.

El avance se da al reconstruir español con información del subtítulo. Cuando V11 debe extraer esa información por sí misma, recupera muy pocas relaciones. Incluso con todas las palabras y sus funciones correctas queda una pérdida importante al predecir cómo se conectan.

## Qué cambió para la cámara

El [programa de investigación](../tools/slt_lsa/README.md#slt-lsa-v11) acepta una secuencia de poses o captura el video completo. Utiliza la geometría, la visibilidad y el movimiento de las manos y la cara a 16 Hz. El detector temporal de V11 genera un conjunto de palabras con repeticiones, función sintáctica y una posible palabra de la que dependen. Un generador neuronal elige una aparición por paso y aprende dónde ubicar los signos de interrogación. Puede copiar formas desconocidas a partir de su entrada. Si el detector omitió una palabra, el generador carece de la opción de agregarla.

La inferencia recibió un clip por vez o lotes de clips independientes, sin la respuesta, la identidad ni el compañero del par. Las referencias se procesaron aparte después de sellar todas las hipótesis visuales. La cámara mantiene la hipótesis oculta salvo petición experimental expresa. Las ventanas pueden abarcar el futuro de una seña. No se ha certificado segmentación continua, latencia conversacional ni generalización a otra persona.

## Comparación de traducción libre

Los 493 clips históricos de siete paneles no comparten claves ni emisiones con el ajuste. No hay identidad certificada de los señantes. La comparación principal concentra 66 de 78 clips en una emisión y la reserva concentra 62 de 64. La recaptura vuelve a usar los mismos videos. Esta evaluación tiene valor diagnóstico y no sustituye una grabación independiente.

F1 de contenido y WER en porcentajes. El F1 excluye 18 palabras frecuentes, incluida «no», por lo que se examina la negación por separado. La WER divide inserciones, omisiones y sustituciones por el número de palabras de referencia. Puede superar el 100 %. Los valores anteriores a V10 proceden del [informe V9](SLT_V9_RESULTS.md), con promedios de réplicas. En V10 se verificaron los archivos y se volvieron a puntuar las hipótesis. V11 promedia puntajes de tres redes antes de cada elección de palabra. Estos modelos difieren también en sus representaciones y presupuestos.

| Modelo | F1 prueba | WER prueba | F1 reserva | WER reserva | Pares correctos en prueba y reserva |
|---|---:|---:|---:|---:|---:|
| V6-B | 1,82 | 102,03 | 1,11 | 100,56 | 0/39 y 0/32 |
| V7-T | 2,11 | 103,34 | 2,27 | 102,21 | 0/39 y 0/32 |
| V8 | 2,66 | 104,96 | 2,02 | 103,03 | 0/39 y 0/32 |
| V9-C | 2,38 | 101,03 | 2,14 | 102,34 | 0/39 y 0/32 |
| V10 | 1,71 | 99,38 | 2,36 | 99,87 | 0/39 y 0/32 |
| V11 | 3,30 | 105,38 | 3,33 | 102,60 | 0/39 y 0/32 |
| V11.3 con enlaces aprendidos | 3,30 | 105,07 | 3,33 | 103,38 | 0/39 y 0/32 |

La [regla de decisión de V11](SLT_V11_PROTOCOL.md) se fijó antes de entrenar. Se mantiene el denominador completo. En los subconjuntos con dos estructuras distintas extraíbles, V11 obtuvo 0/26 y 0/27. Repetir las referencias en la prueba de control obtiene 26/26 y 27/27. Invertirlas obtiene cero. El evaluador penaliza paráfrasis y usa subtítulos que pueden ser imperfectos. Mide una aproximación automática al sentido.

| Panel histórico | Clips | Seguimiento suficiente | F1 contenido | WER | Pares correctos / evaluables / totales |
|---|---:|---:|---:|---:|---:|
| Desarrollo inicial | 92 | 89 | 3,36 | 102,39 | 0 / 31 / 46 |
| Desarrollo adicional | 184 | 183 | 2,19 | 94,56 | 0 / 70 / 92 |
| Prueba principal | 78 | 53 | 3,30 | 105,38 | 0 / 26 / 39 |
| Prueba adicional | 26 | 19 | 1,89 | 93,21 | 0 / 9 / 13 |
| Reserva V8 | 64 | 36 | 3,33 | 102,60 | 0 / 27 / 32 |
| Reserva V9 | 10 | 8 | 3,81 | 93,30 | 0 / 5 / 5 |
| Adicionales V10 | 39 | 31 | 4,49 | 100,87 | Sin pares |

Se evaluaron todas las hipótesis generadas, incluso las que la cámara ocultaría. Cero frases exactas entre 493. En los 227 pares predefinidos hubo 168 evaluables. La reserva V8 carece de marcas de pregunta y negación según el criterio utilizado. Permite medir falsas alarmas para ambas.

## Negación, preguntas y estabilidad

En la prueba principal de V11 con poses históricas aparecieron 14 de 21 marcas negativas y 30 falsas, frente a 2 y 0 con V10. De las 18 preguntas, V11 no produjo ninguna completa y V10 produjo 13 correctas en cuanto a la marca, con otras 40 falsas. V11 logró 0 de 15 clips con núcleo negado, 0 de 18 con tema de pregunta, 0/4 clips con cantidades y 0/9 con referentes según los indicadores correspondientes. En la reserva inventó 40 negaciones y 4 preguntas, y no preservó las cantidades de 9 clips ni los referentes de 5.

| Mismos 78 MP4, poses recalculadas | F1 contenido | WER | Negaciones detectadas / falsas | Preguntas completas detectadas / falsas |
|---|---:|---:|---:|---:|
| V11 | 3,04 | 105,17 | 13 / 31 | 2 / 2 |
| V11.3 | 3,04 | 104,96 | 13 / 31 | 3 / 4 |

Se verificaron los archivos y se procesaron 7.992 muestras. En 25 clips la cobertura de manos fue inferior al 12,5 %. Los 18 pares que conservaron ambas entradas con seguimiento suficiente también fallaron, incluidos sus 12 pares evaluables. La WER de V11 en ese subconjunto fue 109,31 %. Silenciar los 25 clips con cobertura insuficiente dejó la WER total en 106,00 %.

Los dos métodos de extracción coincidieron en la decisión de seguimiento de los 78 clips, pero sólo 11 textos fueron idénticos. En un diagnóstico posterior, reemplazar sólo las manos cambió 52 textos y reemplazar sólo el rostro cambió 52. Los conjuntos de cambios pueden superponerse. Reemplazar sólo el cuerpo no cambió ninguno, de acuerdo con las características del detector principal. Es una diferencia entre dos entradas visuales, distinta de la repetición numérica con los mismos tensores.

El F1 de bigramas de V11 en prueba fue 0,95 frente a 1,71 sin roles, 1,12 con frecuencias de ajuste, 1,28 al intercambiar los videos, 0,80 con disponibilidad y duración, 0,85 con etiquetas permutadas y 0,61 con cuadros mezclados. En reserva fue 0,41 frente a 0,88 sin roles. Ni el aumento del F1 de contenido ni la sensibilidad a las sustituciones bastan para acreditar significado.

## Dónde se pierde el sentido

El [detector visual](SLT_V11_VISION.md) se ajustó con 6.744 secuencias de 50 emisiones. El vocabulario alcanzó 1.581 formas y 2.541 combinaciones de palabra, función y repetición. Con el límite de 32 ocurrencias, sólo 4 de los 78 clips principales caben íntegros en formas conocidas y sólo uno conserva todas las funciones y multiplicidades admisibles. Este límite afecta a la reproducción literal. Una paráfrasis válida podría requerir otras palabras.

En la prueba principal, el modelo visual recuperó 187 de 967 palabras contando repeticiones, 169 palabras con su función y sólo 1 de 875 vínculos no vacíos. En los 493 clips recuperó 1.869 de 8.641 ocurrencias con su función. El error precede al ordenamiento. La siguiente intervención posterior mantuvo el mismo generador salvo en el control sin funciones y sustituyó por separado los insumos. Las filas asistidas reciben información del subtítulo. No se aplicó el límite de 32 en esas filas.

| Entrada al generador, 493 clips | F1 de bigramas | Pares correctos de 168 evaluables |
|---|---:|---:|
| Todas las palabras, funciones y vínculos de referencia | 72,39 | 21 |
| Palabras y funciones correctas, vínculos por frecuencia | 29,42 | 0 |
| Sólo ocurrencias admitidas, vínculos verdaderos aún posibles | 33,79 | 0 |
| Sólo ocurrencias admitidas, vínculos por frecuencia | 23,76 | 0 |
| Palabras correctas sin funciones, generador de control | 35,46 | 2 |
| Video de V11 | 1,35 | 0 |

**Límite léxico observado.** En un [recuento posterior](v11/endpoints11.py) se comprobó, antes de juzgar el orden, si el detector emitió las dos palabras necesarias para cada vínculo literal del subtítulo. Se confirmó la cuenta a partir del texto generado. Sólo aparecieron ambas en 37 de 8.056 vínculos, frente a 35 con señal vacía y 39 con los cuadros mezclados. De 152 relaciones que el extractor de V11 etiquetó como negativas apareció la palabra negativa en 61, su núcleo en 1 y ambas juntas en ninguna. De 1.193 relaciones con sujeto u objeto sólo una conservó ambas palabras. Los vínculos pueden compartir palabras, por lo que es una cota optimista de recuperación literal. Los 152 vínculos de los siete paneles provienen de otro criterio y otra unidad de conteo que los 15 clips principales del evaluador de V7. Una traducción válida podría usar otras palabras.

El inventario retuvo 6.233 de 8.641 ocurrencias y 2.593 de 8.056 vínculos de referencia en el diagnóstico. En 15 clips quedaron todas las ocurrencias. Incluso con todos los vínculos correctos, los 21 aciertos dejan amplio margen de error en español. El mismo analizador interviene en la creación de etiquetas y en la evaluación semántica. Se usó como medida principal de orden el F1 de bigramas, independiente de ese analizador.

## Entrenamiento de español y controles de información

Se ajustaron seis redes de 305.086 parámetros cada una, 16 épocas y tres semillas por alternativa. El ajuste del generador comprendió 5.191 subtítulos de 40 emisiones. Se apartaron 1.553 de otras 10 para este experimento. Esas diez emisiones forman parte del ajuste del detector visual, por lo cual esta partición sólo evalúa la reconstrucción asistida. Ambas alternativas conocían cada palabra de la oración y su multiplicidad, en orden canónico. La estructurada recibió además funciones y formas de las palabras vinculadas. Estas pistas pueden reflejar orden y puntuación. La copia perfecta de palabras por diseño impide evaluar aquí su reconocimiento.

| Reconstrucción asistida | F1 de bigramas | WER | Frases exactas, incluidos los signos ¿? |
|---|---:|---:|---:|
| Con vínculos, 1.553 | 74,65 | 49,70 | 464 |
| Sin funciones ni vínculos, 1.553 | 40,93 | 74,32 | 174 |
| Con vínculos, 1.233 tras exclusiones | 72,67 | 52,13 | 288 |
| Sin funciones ni vínculos, 1.233 tras exclusiones | 36,64 | 76,85 | 80 |

Se excluyeron 320 textos idénticos al ajuste o con al menos cinco palabras consecutivas compartidas. La mejora de orden se observó en 10 de 10 emisiones y superó los 31 puntos por semilla. Intercambiar sujeto y objeto cambió 343 de 402 salidas intervenibles y redujo el F1 de bigramas 8,90 puntos. Mover el vínculo de negación cambió 168 de 178 y redujo el F1 de marca seguida de la misma palabra de 72,86 a 21,05. La vecindad literal es sólo un indicador de alcance.

Entre 759 pares internos de duraciones próximas, V8 distinguió 521 pares de referencia. Hubo 73 aciertos con vínculos correctos, 3 sin funciones ni vínculos, 57 con sujeto y objeto intercambiados, 65 al mover la negación y cero al borrar todos los vínculos sin cambiar de red. Los valores dependen de la puntuación. Al normalizar referencias e hipótesis se obtuvieron 113/539 con vínculos y 8/539 sin funciones ni vínculos.

## Tres ensayos derivados

**V11.1, [movimiento facial](SLT_V11_FACE.md).** En cinco pliegues por emisión de TRAIN se intentó ordenar pares de duración comparable con una sola marca de la clase analizada. La adición de movimientos y cambios de sentido del rostro a 1, 2, 4 y 8 muestras llevó el acierto en 765 pares negativos de 63,53 % a 63,79 %. Al desordenar las muestras faciales válidas dio 64,05 %. En 510 pares de pregunta pasó de 65,49 % a 65,10 %. Los intervalos de remuestreo por emisión de las diferencias fueron de −2,15 a +2,74 y de −3,21 a +2,52 puntos, respectivamente. No se cumplió la regla de incorporación. Esta prueba compara dos puntajes y no evalúa la traducción libre.

**V11.2, [enlaces aprendidos en TRAIN](v11/SLT_V11_LINKS.md).** Un modelo de atención usa las formas, sus terminaciones y sus roles para elegir la palabra de la que depende cada una. Se ajustó durante 18 épocas sobre las 5.191 frases. La comparación vuelve a estimar la frecuencia usando sólo esas mismas frases. La partición interna ya se había usado para desarrollar el generador. Se reporta como diagnóstico asistido, sin búsqueda de semillas.

| Reconstrucción con las palabras y los roles dados | Vínculos correctos / 21.435 | Negación / 246 | F1 de bigramas | WER | Pares V8 / 521 |
|---|---:|---:|---:|---:|---:|
| Frecuencia con umbral de V11 | 3.944 | 22 | 31,14 | 77,16 | 4 |
| Frecuencia sin umbral | 5.062 | 22 | 34,40 | 75,19 | 6 |
| Predictor aprendido | 12.061 | 128 | 48,28 | 70,41 | 26 |

En las 1.233 frases después de las exclusiones, el predictor recuperó 96 de 190 vínculos negativos y 21 de 365 pares evaluables, frente a 16 y 3 por frecuencia con umbral. Durante la preparación se detectaron cuatro enlaces a la misma aparición por segmentación de números y unidades. Se documentó el intento abortado antes del primer paso y se usó una cabeza vacía para esos casos sólo durante el ajuste.

**V11.3, [transferencia visual](v11/SLT_V11_TRANSFER.md).** Se congeló el predictor anterior y se cambiaron únicamente los enlaces de las palabras y funciones que produjo el video. Se archivaron las salidas antes de puntuarlas. La ganancia interna no llegó a la traducción. Sin alterar el conjunto de palabras, el F1 de contenido permaneció igual. No apareció ningún par recuperado y aumentaron las preguntas falsas en la prueba, la recaptura y la reserva. Se descarta el cambio visual.

## Verificación y siguiente paso

La primera verificación en lotes alterados encontró desempates por redondeo en una frase estructurada y 67 del control sin funciones. Se fijó la primera aparición canónica entre puntajes a menos de 1e−9 del máximo y se repitió con los mismos pesos. El resultado final coincidió al invertir el orden y variar los lotes. Se guardaron ambos registros en privado. Se verificaron los eventos visuales en otro orden, la generación desde eventos archivados y los sellos. Se ejecutaron 326 pruebas de software. Un recuento independiente coincidió en 4.114 comprobaciones escalares, incluidas 240 coincidencias de campos sin valor. Los recuentos semánticos anidados no fueron verificados por ese segundo método.

**Prioridad siguiente.** Medir, antes de generar frases, si un detector puede ubicar y recuperar juntos una acción y su argumento en otra emisión de TRAIN. Separar en cada pliegue la cobertura del vocabulario, la recuperación de ambas palabras y la conexión correcta condicionada a que existan ambas. Exigir ventaja sobre reemplazos por duración y visibilidad, etiquetas permutadas, otro clip de la misma emisión y controles sin movimiento. Verificar estabilidad al recapturar. Si los extremos del vínculo faltan, ningún cambio de orden puede recuperarlos en la arquitectura actual. Mantener los siete paneles como históricos y reservar una grabación distinta para la eventual confirmación.
