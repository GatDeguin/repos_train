# SLT-LSA V9 · Qué aprendió el modelo al distinguir dos referentes

**Decisión del 20 de diciembre de 2026** · Mantener la abstención por defecto. Se alcanzó el hito de ajuste en dos videos conocidos. En las grabaciones fuera del ajuste, ninguna variante resolvió un contraste semántico completo. El [protocolo previo al ajuste](SLT_V9_PROTOCOL.md) exigía ambas cosas. Se hicieron exclusivamente pruebas automáticas, sin convocar personas para validación.

## Una diferencia visual que el modelo puede memorizar

Hay dos clips reales de la misma emisión de TRAIN cuyos subtítulos se distinguen en una palabra. En V8 los dos textos se codificaban con los mismos identificadores, `[1, 3, 3, 958, 245, 2]`. El identificador 3 representa una palabra desconocida y el generador lo excluye. V9-L y V9-C agregaron las formas faltantes con datos de ajuste y acertaron ambas frases en generación libre en cada semilla. La puntuación final y las mayúsculas se normalizan. Se conservan los signos de interrogación.

| Entrada del modelo | Video de Etios | Video de Yaris | Pares exactos entre tres semillas |
|---|---|---|---:|
| V9-C, datos correctos | Toyota Etios origen Brasil | Toyota Yaris origen Brasil | 3/3 |
| V9-C, nuevo seguimiento desde el MP4 | Toyota Etios origen Brasil | Toyota Yaris origen Brasil | 3/3 |
| V9-C, entrenamiento con ambos nombres invertidos | Toyota Yaris origen Brasil | Toyota Etios origen Brasil | 0/3 |

La última fila es un control posterior. Se repitieron los 18 ciclos, cambiando únicamente las dos etiquetas de entrenamiento. Las seis salidas siguieron el error inducido. La entrada visual permite distinguir los clips y el modelo puede asignarles cualquiera de los dos nombres. Para demostrar que aprendió el significado falta reproducir el cambio en otra emisión con información visual suficiente.

Intercambiar los videos completos permuta las hipótesis por construcción. Es un control de correspondencia. Para evaluar el efecto del movimiento también se intervinieron los datos antes y después de la codificación.

| Intervención sobre el par de ajuste | L | C |
|---|---:|---:|
| Duración igualada dentro del par | 3/3 | 3/3 |
| Señal nula con duración conservada | 0/3 | 0/3 |
| Intervalos de 250 ms ya codificados, en orden inverso | 3/3 | 3/3 |
| Los mismos intervalos en orden aleatorio | 3/3 | 3/3 |
| Muestras a 16 Hz invertidas antes de recalcular movimiento y contexto | 3/3 | 2/3 |
| Recorte de 0,4 s por extremo | 3/3 | 3/3 |
| Desactivación del canal de imagen y contexto | 2/3 | 2/3 |
| Ocultación de gráficos y reloj | 3/3 | 3/3 |

La máscara gráfica apenas afectó lo que llega al modelo. Cambió 72 píxeles de un recorte en un clip y ninguno en el otro. No permite descartar todos los atajos. La inversión temprana también puede cambiar la fase de muestreo de los recortes. La inversión tardía conserva información temporal dentro de cada intervalo.

En otra prueba se trasplantaron conjuntos de características entre clips, manteniendo la duración del receptor. V9-C siguió al donante en 6 de 6 casos con el conjunto completo, 5 de 6 con posiciones, velocidades y máscaras, 1 de 6 con el bloque contextual y 0 de 6 al mover sólo las manos o sólo el rostro. Los conteos son dos direcciones por tres semillas. El contexto incluye geometría e imagen. Estas intervenciones sintéticas no identifican una seña específica.

## Comparación en traducción libre

Los valores son medias de las semillas 61201, 61202 y 61203. F1 de contenido mide la coincidencia de palabras después de quitar términos frecuentes, en escala de 0 a 100. WER divide la suma de operaciones de edición por la cantidad de palabras de referencia. Las inserciones pueden llevarla por encima del 100 %. Una salida vacía tendría WER de 100 % en estos paneles.

| Modelo | F1 prueba | WER prueba | F1 reserva | WER reserva | Pares semánticos en prueba y reserva |
|---|---:|---:|---:|---:|---:|
| V6-B histórica | 1,82 | 102,03 % | 1,11 | 100,56 % | 0/39 y 0/32 |
| V7-T histórica | 2,11 | 103,34 % | 2,27 | 102,21 % | 0/39 y 0/32 |
| V8 reproducida | 2,66 | 104,96 % | 2,02 | 103,03 % | 0/39 y 0/32 |
| V9-K · vocabulario original | 2,28 | 105,31 % | 2,29 | 103,94 % | 0/39 y 0/32 |
| V9-L · 270 formas adicionales | 1,96 | 102,69 % | 2,39 | 103,55 % | 0/39 y 0/32 |
| V9-C · vocabulario ampliado y contraste | 2,38 | 101,03 % | 2,14 | 102,34 % | 0/39 y 0/32 |
| V9-D · fragmentos, exploratoria | 2,20 | 103,65 % | 1,89 | 104,33 % | 0/39 y 0/32 |

El denominador principal cuenta todos los pares. El evaluador de V8 pudo extraer dos estructuras distinguibles en 26 de 39 pares de prueba y 27 de 32 de reserva. Los resultados también son cero sobre esos subconjuntos. La comparación histórica usa las puntuaciones archivadas de V6-B y V7-T. Se volvieron a extraer las señales de V8 y se comprobaron sus predicciones originales.

C reduce el WER de prueba en 3,93 puntos frente a V8 y pierde 0,28 de F1 de contenido. En F1 gana en 14 pares, empata en 15 y pierde en 10. En reserva gana 0,11 puntos de F1. Al invertir los intervalos de C, el F1 sube de 2,38 a 2,51 en prueba y de 2,14 a 2,43 en reserva. Con el video opuesto baja a 1,58 y 1,46. La dependencia del video no garantiza el uso correcto de la secuencia.

| Semilla de C | Pares exactos de ajuste sobre 180 | F1 prueba | WER prueba | F1 reserva | WER reserva |
|---|---:|---:|---:|---:|---:|
| 61201 | 129 | 2,39 | 101,86 % | 2,59 | 99,61 % |
| 61202 | 120 | 2,59 | 100,52 % | 1,81 | 101,43 % |
| 61203 | 126 | 2,17 | 100,72 % | 2,00 | 105,97 % |

En los 180 pares de ajuste, V8 recupera en promedio 6 pares exactos, K recupera 40, L llega a 127 y C a 125. La diferencia principal procede de ampliar el vocabulario y reajustar el decodificador. El contraste no supera a L en ajuste. En la prueba de 78 clips ninguna semilla de K, L, C o D recupera siquiera una frase exacta. Con el criterio más laxo de V7, C obtiene un par en la segunda semilla. Ese criterio sólo requiere marcas compatibles y alguna coincidencia léxica en ambos lados.

### Negaciones y preguntas

| Modelo | F1 marca negativa | F1 núcleo negado | F1 pregunta con ambos signos | F1 tipo de pregunta | F1 tema |
|---|---:|---:|---:|---:|---:|
| V6-B | 43,41 | 1,39 | 0,00 | 0,00 | 0,00 |
| V7-T | 37,01 | 1,11 | 16,03 | 9,52 | 0,00 |
| V8 | 38,02 | 0,00 | 19,36 | 10,89 | 0,00 |
| V9-K | 29,40 | 1,45 | 14,31 | 6,07 | 0,00 |
| V9-L | 25,93 | 4,35 | 11,36 | 8,34 | 0,00 |
| V9-C | 27,14 | 4,60 | 12,29 | 3,03 | 0,00 |
| V9-D | 35,48 | 2,54 | 8,33 | 0,00 | 0,00 |

Hay 21 referencias con marca negativa y 18 interrogativas. C acierta de media 7,33 marcas negativas y añade 25,33 falsas. El analizador de V7 encuentra núcleos negativos en 15 referencias. C recupera en promedio un núcleo. Ninguna de las 18 preguntas conserva el tema. En la reserva de 64 clips, sin esas marcas en las referencias, C produce 27 negaciones y 3 preguntas completas por semilla en promedio.

### Cuánto afecta el vocabulario

V8 carecía de 157 de las 967 apariciones de palabras en prueba. L y C reducen el déficit a 154. Sólo tres pares podrían escribirse completos aun con un predictor perfecto de palabras. Por eso se entrenó D después de ver los resultados iniciales. D conserva las palabras conocidas y usa un vocabulario BPE con respaldo por bytes aprendido de los textos de 6.744 ejemplos de TRAIN. El ajuste visual sigue limitado a los mismos 365 clips.

El ciclo de codificación y decodificación reconstruye las palabras y signos de los 8.459 subtítulos. En 23 casos harían falta más de 96 pasos. Las 78 referencias principales caben en 42 pasos o menos. D produce en promedio 49,33 palabras ajenas al léxico de V8 en esos clips y acierta 0 de 157, incluso comparando por frecuencia de palabra dentro del clip e ignorando el orden. En reserva acierta 0 de 111. Quedó resuelta la representación de esas formas. Su asociación con el video sigue abierta.

## Datos, calidad de la imagen y límites de interpretación

Se verificaron 856 MP4 y 856 archivos de pose contra sus hashes LFS. El análisis usó 853 clips únicos, con 365 de ajuste y 488 externos al ajuste. Tres candidatos de TRAIN quedaron fuera. Las vistas repetidas con otras intervenciones o agrupaciones no agregan videos. En la comparación principal se conserva la selección original para evitar favorecer una variante después de ver sus resultados.

- En los 765.334 emparejamientos dentro de la misma emisión, el filtro textual de una palabra modificada, dos anclas de contenido y cambio clasificable encontró un solo candidato estricto, en TRAIN. Los dos recortes de autos tienen dos cuadros contiguos muy similares en su frontera. Recortar los extremos mantiene ambos aciertos. Los subtítulos no permiten certificar que la diferencia sea una única seña.
- En la prueba principal hay 66, 10 y 2 clips por emisión. Sin la dominante, C tiene 1,25 de F1 de contenido en los 12 restantes. En la reserva hay 62 y 2. Los identificadores de señantes faltan en las 8.459 filas. La separación por emisión no prueba independencia por persona.
- En 13 pares adicionales de prueba, 46 y 92 de desarrollo y 5 y 19 contrastes reagrupados por tema, V8, K, L y C obtienen cero pares semánticos. Las dos reagrupaciones reutilizan clips. El grupo temático de prueba incluye dos cambios de acción, dos de negación y uno de pregunta.
- Se eligieron cinco pares adicionales de TEST por coincidencia temática y diferencias de contenido, sin repetir claves. Corresponden a dos emisiones ya representadas en TEST. Ocho fragmentos quedan a unos 0,06 s de otros recortes históricos. Pueden compartir imágenes de borde. Todos son afirmativos según las referencias. C obtiene F1 de contenido 1,01 y WER 96,74 %, frente a 1,23 y 95,88 % de V8. Los cinco modelos probados fallan en todos los pares. Esta reserva es exploratoria.

### Repetición con requisitos de visibilidad

El control de cámara exige 12 muestras o más, al menos 12,5 % de puntos manuales observados y un percentil 90 del intervalo de muestreo menor que 200 ms. Aplicado después al conjunto de poses, deja 53 de 78 clips principales, 36 de 64 de reserva y 8 de 10 nuevos. Se conservaron sólo pares completos. Los contrastes no se recuperan con esta restricción.

| Subconjunto posterior | Pares completos | F1 V8 | F1 V9-C | Pares semánticos C |
|---|---:|---:|---:|---:|
| Prueba principal | 18 | 1,36 | 1,94 | 0/18 |
| Reserva V8 | 15 | 2,43 | 2,09 | 0/15 |
| Reserva nueva | 3 | 1,59 | 0,62 | 0/3 |
| Misma reserva con seguimiento desde MP4 | 3 | 3,03 | 1,01 | 0/3 |

Se reconstruyeron 16 clips desde los MP4 con MediaPipe sin usar las poses adjuntas. En los fotogramas muestreados del grupo nuevo, cuatro de los cinco pares incluyen dos personas en alguna toma. Sólo el segundo mostró una única persona a ambos lados. En ese par todos fallaron, tanto con las poses originales como al repetir desde píxeles. Se trata de una inspección automática de encuadre, sin certificación de identidad ni del contenido de las señas.

Dos tomas con pantalla partida fallaron el requisito de manos. Se ensayó una recuperación separada recortando el 60 % central de la altura en cada mitad y comparando la cobertura, sin utilizar texto. En ambas ganó la derecha. El soporte de manos pasó de 0 % a 54,83 % y de 1,03 % a 51,38 %. Con las dos recuperaciones, C tuvo F1 0,61, WER 96,22 % y cero pares de cinco. La cobertura no identifica por sí sola al interlocutor correcto. Es un diagnóstico excluido de la inferencia normal.

### Qué puede medir el evaluador

La puntuación semántica de V8 exige recuperar en ambos lados la estructura que el analizador extrae del español y acercarse más a la propia referencia que a la opuesta. Considera negación, pregunta, cantidad, acción, sujeto, objeto y referente. Al ingresar los subtítulos originales como predicciones, acepta 26 de 26 pares elegibles de prueba. Si se quita la puntuación que el modelo no genera, acepta sólo 12. Hasta el par Toyota puede fallar por la coma.

Para medir este sesgo se repitió el análisis normalizando ambos lados y se añadió coincidencia exacta independiente del analizador. Con la normalización bilateral, C pasa de 19,67 a 53,33 pares semánticos en ajuste, con denominadores elegibles diferentes. En prueba y reserva los aciertos siguen en cero. La métrica automática puede penalizar paráfrasis legítimas. Tampoco puede verificar que el subtítulo esté alineado con el instante exacto del gesto.

## Implementación y reproducibilidad

Cada modelo parte de la V8 completa de su semilla, congelada y verificada tensor por tensor. La nueva rama combina vecindades temporales y atención sobre cuatro posiciones relativas. El decodificador recurrente se inicializa desde V8. K tiene 1.313.516 parámetros entrenables, L y C tienen 1.417.736 y D tiene 1.609.578. Se usaron 18 épocas, 17 pasos por época y el último estado de cada ejecución, sin elegir la mejor semilla. El lote focal adicional de seis ejemplos en cada época es deliberado y favorece su memorización.

C suma a la entropía cruzada dos penalizaciones con pesos 0,18 y 0,13. La primera compara palabras exclusivas con las del video opuesto manteniendo el prefijo correcto durante el entrenamiento. La segunda desordena la memoria temporal con las pistas globales fijas. La generación libre empieza con el token inicial y sólo recibe señales visuales. D, el intercambio de características, el control de etiquetas erróneas y los análisis de calidad son exploraciones posteriores.

Las 96 colecciones principales y las 15 de D se reprodujeron cambiando el orden y el tamaño de lote para la entrada real. Un auditor separado recalculó las métricas léxicas y de marcas en 888 series principales. El paquete conserva las salidas, sus huellas y las métricas por semilla. Las 232 pruebas de software pasaron. Ver la [guía de ejecución](../tools/slt_lsa/README.md#slt-lsa-v9).

**Siguiente hito recomendado.** Antes de ampliar el decodificador, localizar contrastes repetidos en distintas emisiones con encuadre de una persona y cobertura manual suficiente. Reservar una emisión completa antes de ajustar. Exigir que el referente, la negación o la pregunta se recupere en ambos videos de esa emisión y caiga al intercambiar la señal pertinente. Los cinco pares exploratorios ya fueron examinados y no deben reutilizarse como prueba inédita.
