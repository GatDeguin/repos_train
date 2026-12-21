# SLT-LSA V14 · Negaciones y preguntas con un solo señante por toma

**Decisión del 21 de diciembre de 2026.** Mantener el filtro de un solo señante y la abstención de la interfaz. V14 acertó los dos miembros de seis pares adicionales de cada tipo frente a la referencia histórica, con 18 falsas alarmas adicionales por eje. La prueba de localización dentro de una toma dio 28 aciertos en 56 casos. Sigue sin demostrarse que el sistema reconozca qué se niega o pregunta y lo conserve al traducir. La salida en español continúa desactivada. No se inició validación humana.

## Material y comparación

Se cruzaron los 8.459 registros de [LSA-T](https://midusi.github.io/LSA-T/) y [GloSL](https://huggingface.co/datasets/pedroodb/glosl-lsat/tree/2d50746aac2d6640a5d955e26264424b93401a28). Ninguna fila tenía conteo de señantes igual a uno. Un cero sólo permitió proponer el clip para revisión. Se descartaron preventivamente todos los registros con conteo de dos o más. El [protocolo previo](SLT_V14_PROTOCOL.md) fija los criterios, los controles y las reglas de decisión.

| Etapa | Tomas |
|---|---:|
| Inventario histórico utilizable de TRAIN | 6.744 |
| Candidatas por metadatos | 2.249 |
| Tras filtros de calidad, duplicación y exclusiones históricas | 1.823 |
| Lista fijada para examinar video | 815 |
| Superaron el control automático de todos los cuadros | 573 |
| Admitidas después de la inspección adicional | 453 |

Se leyeron 214.852 cuadros de los MP4. Se comprobaron reloj, huellas, número y continuidad de rostros y cambios de plano. El asistente inspeccionó siete vistas uniformes y el cuadro de mayor cambio de cada candidata que pasó el control automático. Excluyó 120 por presencia de otras personas, transiciones o dudas. La criba puede omitir una aparición breve. Una persona por toma permite que la persona cambie entre grabaciones.

Las tomas admitidas suman 111.950 cuadros y 62 min 23 s en 47 emisiones de 44 grupos. La selección enriquecida en marcas limita la extrapolación de frecuencias. En una auditoría separada sólo seis de las 78 tomas históricas del panel final pasaron la criba. Esas seis quedaron fuera de este ajuste y de las métricas. Las ocho emisiones de DEV y las cinco de TEST ya tuvieron exposición en ciclos anteriores.

Se rotaron cinco pliegues por grupos de emisión. En cada vuelta se ajustó con tres, se calibró con uno y se evaluó con el restante. Las etiquetas automáticas provienen de los subtítulos. Pueden no coincidir con el gesto o su instante. En inferencia sólo se usaron secuencias corporales, faciales y manuales a 16 Hz y su disponibilidad. Cada toma se puntuó por separado.

- **V13 histórica** recupera predicciones archivadas fuera del pliegue. El entrenamiento original admitía material de varias personas. Sólo se consultaron puntajes de las tomas admitidas.
- **V13 reentrenada** vuelve a ajustar la red únicamente con la selección individual, dos semillas y ocho épocas por pliegue. Es la referencia que permite comparar con los mismos datos de aprendizaje.
- **V14** aprende dos clasificadores regularizados con 756 rasgos de movimiento. Las magnitudes y reversiones son simétricas al invertir el tiempo.
- **V14-D** suma 300 rasgos sensibles al sentido del movimiento. El [ensayo adicional](SLT_V14_DIRECTION.md) quedó especificado por separado.

## Lectura de las tablas

Cada par contiene un clip con marca y otro sin ella, de la misma emisión, sin solapamiento, con una razón de duración de hasta 1,25 y la misma etiqueta conocida en el otro eje. Pueden cambiar otras partes del contenido. No se repiten clips dentro de un eje. Quince aparecen en ambos. **Orden** cuenta cuándo la toma marcada obtiene mayor puntaje. **Ambos bien** exige además que cada toma caiga del lado correcto del umbral. La tasa de orden da medio punto por empate. La exactitud balanceada promedia sensibilidad y especificidad por toma. Los intervalos se estimaron con 5.000 remuestreos de grupos emparejados. Se redondeó después de calcular cada diferencia. V13 sin calificativo en las tablas por pliegue indica la histórica.

### Negación

453 tomas con marca conocida, 0 sin etiqueta utilizable para este eje. Los pares involucran 33 grupos. VP, FP y FN son verdaderos positivos, falsos positivos y falsos negativos en los clips de etiqueta conocida.

| Método | Orden | Tasa | Ambos bien | VP | FP | FN | Sensibilidad | Especificidad | Exactitud balanceada |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V13 histórica | 66 / 94 | 70,21 % | 26 / 94 | 43 | 65 | 80 | 34,96 % | 80,30 % | 57,63 % |
| V13 reentrenada | 57 / 94 | 60,64 % | 28 / 94 | 51 | 88 | 72 | 41,46 % | 73,33 % | 57,40 % |
| V14 | 63 / 94 | 67,02 % | 32 / 94 | 54 | 83 | 69 | 43,90 % | 74,85 % | 59,38 % |
| V14-D | 61 / 94 | 64,89 % | 34 / 94 | 55 | 83 | 68 | 44,72 % | 74,85 % | 59,78 % |

La diferencia de exactitud balanceada entre V14 y V13 histórica fue de +1,74 puntos porcentuales, con intervalo del 95 % de -3,45 a +7,02. Frente a V13 reentrenada, el intervalo fue de -2,91 a +6,92 puntos.

| Comparación de orden | Tasa | IC del 95 % de la ventaja de V14 en puntos |
|---|---:|---:|
| V13 histórica | 70,21 % | -13,75 a +6,00 |
| V13 reentrenada | 60,64 % | -6,41 a +19,77 |
| Sólo duración y cobertura | 52,13 % | -1,18 a +31,18 |
| Etiquetas permutadas | 48,94 % | +4,55 a +34,44 |
| Cuadros mezclados | 56,38 % | +1,04 a +20,01 |
| Cuadros invertidos | 67,02 % | +0,00 a +0,00 |
| Cuadro repetido | 50,00 % | +8,65 a +25,83 |
| Vacío | 50,00 % | +8,65 a +25,83 |
| Sin bloque de manos | 63,83 % | -2,50 a +8,79 |
| Sin bloques de cabeza | 62,77 % | -3,53 a +11,76 |
| Sin bloques que usan cara | 57,45 % | -0,73 a +21,43 |

V14-D obtuvo 59,78 % de exactitud balanceada con reproducción directa y 59,48 % al invertir. Del orden inverso al directo corrigió 28 decisiones e introdujo 26 errores. El intervalo de la diferencia de exactitud balanceada frente a V14 fue de -1,47 a +2,29 puntos. Frente a la propia V14-D invertida fue de -2,51 a +3,47 puntos.

| Pliegue | Clips conocidos | Pares | Ambos bien V13 | Ambos bien V14 | Exactitud balanceada V13 | Exactitud balanceada V14 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 86 | 15 | 5 | 7 | 60,22 % | 61,96 % |
| 1 | 100 | 24 | 4 | 4 | 58,16 % | 56,71 % |
| 2 | 116 | 31 | 8 | 7 | 52,29 % | 52,04 % |
| 3 | 72 | 14 | 6 | 8 | 60,80 % | 67,54 % |
| 4 | 79 | 10 | 3 | 6 | 60,16 % | 76,21 % |

### Pregunta

440 tomas con marca conocida, 13 sin etiqueta utilizable para este eje. Los pares involucran 23 grupos. VP, FP y FN son verdaderos positivos, falsos positivos y falsos negativos en los clips de etiqueta conocida.

| Método | Orden | Tasa | Ambos bien | VP | FP | FN | Sensibilidad | Especificidad | Exactitud balanceada |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V13 histórica | 24 / 49 | 48,98 % | 5 / 49 | 8 | 28 | 64 | 11,11 % | 92,39 % | 51,75 % |
| V13 reentrenada | 32 / 49 | 65,31 % | 9 / 49 | 17 | 61 | 55 | 23,61 % | 83,42 % | 53,52 % |
| V14 | 26 / 49 | 53,06 % | 11 / 49 | 23 | 46 | 49 | 31,94 % | 87,50 % | 59,72 % |
| V14-D | 29 / 49 | 59,18 % | 10 / 49 | 27 | 49 | 45 | 37,50 % | 86,68 % | 62,09 % |

La diferencia de exactitud balanceada entre V14 y V13 histórica fue de +7,97 puntos porcentuales, con intervalo del 95 % de +2,33 a +13,20. Frente a V13 reentrenada, el intervalo fue de -0,06 a +12,70 puntos.

| Comparación de orden | Tasa | IC del 95 % de la ventaja de V14 en puntos |
|---|---:|---:|
| V13 histórica | 48,98 % | -12,77 a +19,15 |
| V13 reentrenada | 65,31 % | -27,66 a +4,88 |
| Sólo duración y cobertura | 44,90 % | -13,64 a +32,56 |
| Etiquetas permutadas | 59,18 % | -23,40 a +11,32 |
| Cuadros mezclados | 46,94 % | -10,53 a +18,92 |
| Cuadros invertidos | 53,06 % | +0,00 a +0,00 |
| Cuadro repetido | 50,00 % | -10,79 a +16,67 |
| Vacío | 50,00 % | -10,79 a +16,67 |
| Sin bloque de manos | 61,22 % | -17,50 a -1,75 |
| Sin bloques de cabeza | 46,94 % | -9,62 a +26,19 |
| Sin bloques que usan cara | 34,69 % | +1,82 a +35,56 |

V14-D obtuvo 62,09 % de exactitud balanceada con reproducción directa y 60,16 % al invertir. Del orden inverso al directo corrigió 24 decisiones e introdujo 18 errores. El intervalo de la diferencia de exactitud balanceada frente a V14 fue de -0,90 a +6,00 puntos. Frente a la propia V14-D invertida fue de -1,67 a +5,39 puntos.

| Pliegue | Clips conocidos | Pares | Ambos bien V13 | Ambos bien V14 | Exactitud balanceada V13 | Exactitud balanceada V14 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 82 | 9 | 2 | 1 | 57,19 % | 57,41 % |
| 1 | 95 | 11 | 0 | 3 | 50,00 % | 69,08 % |
| 2 | 115 | 11 | 1 | 4 | 51,70 % | 58,95 % |
| 3 | 70 | 7 | 1 | 0 | 54,17 % | 51,67 % |
| 4 | 78 | 11 | 1 | 3 | 48,29 % | 57,76 % |

## ¿Puede ubicar el cambio dentro de la misma toma?

Se fijaron antes de consultar los márgenes locales dos ventanas disjuntas de igual duración, de 1,5 a 3 segundos, en cada una de 56 tomas de 31 grupos. Un segmento de subtítulo tenía marca negativa y el otro carecía de ella. Se mantuvieron la persona, el entorno y la emisión. Se puntuaron las ventanas individualmente con pesos congelados que excluían el grupo.

| Condición | Puntuación mayor en la ventana marcada | Empates |
|---|---:|---:|
| V14 | 28/56 | 0 |
| V14 con cuadros mezclados | 26/56 | 0 |
| V14 con cuadros invertidos | 28/56 | 0 |
| V14 con cuadro fijo o sin señal, por condición | 0/56 | 56 |
| V13 histórica, promedio local con contexto de bloques vecinos | 32/56 | 0 |

El intervalo del 95 % para V14 fue de 37,50 % a 62,12 %. Frente a la mezcla, la ventaja fue de 3,57 puntos con intervalo de −10,21 a +16,07. Los cuatro desfases previstos, de medio y un segundo en los dos sentidos, tampoco produjeron diferencias concluyentes. En 42 casos con control posicional de la misma emisión, el margen favoreció el objetivo en 18 y la posición equivalente del control en 15. El resultado es compatible con azar. Tanto la alineación del subtítulo como el aprendizaje a escala de clip pueden contribuir al fallo.

## Qué cambió en la interfaz

Con una decisión forzada, las entradas vacías o congeladas se etiquetaban como pregunta en las 440 tomas con etiqueta conocida, incluidas 368 falsas alarmas por condición. Los empates de todos los pares ocultaban este defecto. Después de cerrar la evaluación, se agregó una verificación de cobertura, continuidad y movimiento antes de devolver márgenes. La interfaz se abstuvo en 453/453 entradas vacías y 453/453 congeladas. Conservó los márgenes de las 453 tomas reales. Las tablas siguen mostrando los resultados forzados originales. Falta comprobar el efecto del ruido de una cámara sobre una persona inmóvil.

Se repitió la extracción desde cinco MP4, uno por pliegue, con selección previa por duración. Las diez decisiones coincidieron con la ruta de poses archivada. La prueba verifica integración. No mide exactitud lingüística ni funcionamiento de una webcam en vivo. La [interfaz](../tools/slt_lsa/README.md#slt-lsa-v14) restringe la inferencia a tomas verificadas y permite revisar el encuadre de material nuevo.

## Criterios que quedaron abiertos

1. Ningún eje llegó a 100 pares. En negación el orden de V14 retrocedió frente a V13 histórica. En pregunta, incluso el control con etiquetas permutadas obtuvo 29/49 frente a 26/49 de V14. La mejora en exactitud balanceada de preguntas frente a V13 histórica tiene un intervalo positivo, pero el intervalo frente al reentrenamiento comparable incluye cero. En ambos ejes aumentaron las falsas alarmas frente a la referencia histórica.
2. V14-D cambia decisiones al invertir el video. Los intervalos no establecen una ventaja de usar el sentido correcto. Tampoco hay evidencia suficiente para atribuir el efecto a una región corporal específica.
3. Los 1.008 candidatos restantes del filtro inicial carecen de positivos conocidos en ambos ejes. Incluso si se admitieran todos como controles, el emparejamiento fijado daría 115 pares de negación y 56 de pregunta. Sólo hay 72 preguntas positivas con la otra marca conocida. Hacen falta al menos 28 positivas adicionales para llegar a 100 pares aun en el mejor caso.
4. Se probó el aprendizaje temporal local con supervisión débil en la ampliación V14-L que sigue. Las 56 tomas ya inspeccionadas sirven para desarrollo. Una confirmación requiere nuevas grabaciones, con referencia temporal que permita separar la marca del contenido afectado. El criterio final sigue siendo el cambio correcto en una frase generada libremente conservando el resto del significado.

## V14-L · ¿Ayuda enseñar al modelo dónde buscar?

El [experimento local](SLT_V14_LOCAL.md) se fijó después de conocer el 28/56 de V14 y antes de ajustar esta variante. Se reutilizaron las tomas de desarrollo, separando por grupo los ejemplos de cada ajuste y evaluación. En lugar de entrenar con una etiqueta para la toma entera se aprendió a asignar un puntaje mayor al fragmento con marca negativa que al otro fragmento de esa toma. Se conservaron los rasgos de V14. Según el pliegue, hubo entre 26 y 40 ejemplos de ajuste. El modelo puntúa cada fragmento por separado.

| Prueba de negación | V14 | V14-L | V14-L con cuadros mezclados |
|---|---:|---:|---:|
| Ordenar dos ventanas dadas dentro de la toma | 28/56 | 29/56 | 23/56 |
| Localizar el segmento en el barrido sin cortes dados | 27/56 | 22/56 | 20/56 |
| Ordenar dos tomas por su máximo en el barrido | 63/94 | 58/94 | 55/94 |

Con los recortes dados, la diferencia frente a V14 fue de +1,79 puntos porcentuales, con intervalo del 95 % de −18,33 a +21,43. Las orientaciones aleatorias de ajuste dieron 25/56. Con la marca al principio V14-L acertó 16/32 y al final 13/24. En la comparación de posición logró 22/42 frente a 17/42 en los controles. La entrada vacía y el cuadro repetido siempre empataron.

El barrido procesó 6.786 ventanas de 1,5 segundos en 453 tomas con paso de medio segundo y una última ventana ajustada al final. Sólo después de elegir la ventana de puntaje máximo se comprobó si su centro caía dentro del segmento con marca. Elegir una ventana al azar por toma habría dado en promedio 44,49 %. V14-L logró 39,29 %, con una diferencia de −5,20 puntos frente a ese control e intervalo de −15,95 a +4,99. Frente a V14 el intervalo de la diferencia fue de −25,00 a +6,00 puntos. Los máximos entre tomas pueden depender de la duración y no prueban una localización correcta.

**Decisión adicional.** No se cumplieron los criterios de comparación ni de barrido. El aprendizaje local ensayado no justifica cambiar la interfaz. Se necesitan referencias temporales más precisas para distinguir el error de alineación del error del detector. No se elegirán desfases ni recortes en función de estas 56 respuestas. El segundo ajuste reprodujo los pesos y las predicciones. Un recuento independiente confirmó los resultados de las tres pruebas y sus controles.

## Verificación

El recuento independiente contrastó 1.159 campos por informe. Un segundo entrenamiento desde cero reprodujo los informes y sellos de predicción de ambas variantes. Pasaron 269 pruebas del módulo, incluidas cuatro de V14-L, y diez pruebas adicionales de localización. El paquete privado conserva los manifiestos, las poses, los pesos, los márgenes, el plan temporal y las instrucciones de reproducción. En esta rama sólo se publican código y resultados agregados.
