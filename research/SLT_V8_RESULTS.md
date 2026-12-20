# SLT-LSA V8 · ¿Cambia la traducción cuando cambia el mensaje?

**La V8 aprendió regularidades visuales, pero no demostró traducir cambios de significado en LSA continua.** Las tres semillas obtuvieron cero aciertos semánticos en 39 pares de prueba y en 32 pares nuevos. La ventaja léxica sobre V7 en prueba se invirtió en la reserva. El error de palabras aumentó en ambas. Se mantiene la abstención de la aplicación y no se inicia validación humana.

[Protocolo previo](https://github.com/GatDeguin/repos_train/blob/f7786e4a65ce8f3ec39068692b6fca638638187f/research/SLT_V8_PROTOCOL.md) · [Código y pruebas](https://github.com/GatDeguin/repos_train/tree/12b75b4c78419388581d0e51ab9b3206d4e3384f/tools/slt_lsa) · [Instrucciones](../tools/slt_lsa/README.md#slt-lsa-v8)

## Traducción generada desde el video

Cada celda informa la media de las semillas 61201, 61202 y 61203. F1 de contenido mide coincidencia léxica con el subtítulo luego de quitar palabras frecuentes. Se calcula por clip y se promedia, en una escala de 0 a 100. WER divide ediciones de palabras por el número de palabras de referencia del panel. Menos es mejor y las inserciones pueden llevarlo por encima del 100 %. Las cifras de F1 no son porcentajes de frases traducidas.

| Modelo | F1 prueba | WER prueba | F1 reserva | WER reserva | Pares semánticos en prueba y reserva |
|---|---:|---:|---:|---:|---:|
| B · V6-B original | 1,82 | 102,03 % | 1,11 | 100,56 % | 0/39 y 0/32 |
| P · V6-B con signos | 2,19 | 101,21 % | 1,28 | 100,26 % | 0/39 y 0/32 |
| T · V7 conjunta | 2,11 | 103,34 % | 2,27 | 102,21 % | 0/39 y 0/32 |
| Z · V8 con ajuste básico | 2,64 | 103,41 % | 1,78 | 103,33 % | 0/39 y 0/32 |
| V · V8 completa | 2,66 | 104,96 % | 2,02 | 103,03 % | 0/39 y 0/32 |

En prueba, V sólo aventaja a Z en 0,02 puntos de F1. Contra T gana en 13 pares, empata en 19 y pierde en 7 en el F1 medio por par. En reserva gana en 6, empata en 15 y pierde en 11. V consigue 2,55, 2,50 y 2,94 puntos en prueba y 2,40, 2,05 y 1,62 en reserva. Las tres semillas comparten muestras y preentrenamiento. No son tres estudios independientes.

La prueba principal abarca tres emisiones con 66, 10 y 2 clips. Al quitar la más numerosa quedan sólo 12 clips y el F1 de V queda en 2,71 frente a 3,96 de T. En reserva hay 62 y 2 clips por emisión. Ambas emisiones ya estaban representadas por otros fragmentos. Eliminar la mayor deja un único par. No hay base para concluir generalización entre señantes ni significación por emisión.

## Qué pasó con las negaciones y las preguntas

La prueba principal contiene 21 referencias con negación y 18 con pregunta. Se distingue la presencia de la marca del significado al que se aplica. Todas las columnas son F1 de 0 a 100.

| Modelo | Negación | Núcleo negado | Pregunta completa | Tipo de pregunta | Tema de pregunta |
|---|---:|---:|---:|---:|---:|
| B | 43,41 | 1,39 | 0,00 | 0,00 | 0,00 |
| P | 43,53 | 1,45 | 24,53 | 6,06 | 0,00 |
| T | 37,01 | 1,11 | 16,03 | 9,52 | 0,00 |
| Z | 43,34 | 3,90 | 20,19 | 11,48 | 0,00 |
| V | 38,02 | 0,00 | 19,36 | 10,89 | 0,00 |

El análisis gramatical de V7 encontró núcleos de negación en 15 referencias y tema en las 18 preguntas. V no logró conservar esos núcleos ni esos temas. En los 64 clips nuevos sin negaciones ni preguntas según el etiquetado previo, V produjo en promedio 23,67 falsas marcas de negación y 3 preguntas completas. El análisis adicional detectó cantidades en nueve referencias de reserva y cantidades espurias en 5,33 clips por semilla. Las etiquetas automáticas pueden equivocarse.

**Un caso verificable.** En el segundo contraste temático de prueba se pregunta quién participa de un proyecto y, en otro fragmento, cómo surgió y qué objetivos tiene. Con la primera semilla, V responde «no hay personal ni» y «él es el médico de la boca?». Cambia la cadena de texto, se pierde el proyecto y aparece contenido ajeno. Se puede reproducir en los elementos 14 y 63 de la prueba histórica sin filtrar, numerados desde uno.

## Prueba semántica automática

Se congelaron 90 archivos de predicciones y se compararon con los subtítulos sólo después de generar. Para acreditar un par se exige que las dos salidas compartan con su referencia al menos dos lemas, una relación de dependencia y un Dice de lemas de 0,50 o más. También han de conservar las acciones, los argumentos, los referentes, las cantidades asociadas a su núcleo, la negación y el tipo y tema de las preguntas según las reglas del evaluador. Cada salida debe ajustarse mejor a su propia referencia que a la opuesta en el conjunto de señales. El criterio puede penalizar paráfrasis válidas. Los subtítulos españoles aportan supervisión débil y no certifican por sí solos lo expresado en LSA.

| Panel | Clips | Pares aptos / totales | F1 B | F1 P | F1 T | F1 Z | F1 V | WER V |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prueba filtrada | 78 | 26/39 | 1,82 | 2,19 | 2,11 | 2,64 | 2,66 | 104,96 % |
| Reserva prospectiva | 64 | 27/32 | 1,11 | 1,28 | 2,27 | 1,78 | 2,02 | 103,03 % |
| Prueba adicional filtrada | 26 | 9/13 | 2,79 | 2,96 | 3,05 | 3,04 | 2,57 | 96,40 % |
| Desarrollo filtrado | 92 | 31/46 | 0,93 | 1,42 | 1,67 | 1,84 | 2,01 | 103,78 % |
| Desarrollo adicional filtrado | 184 | 70/92 | 1,87 | 1,86 | 1,80 | 2,06 | 1,89 | 96,57 % |
| Seguimiento recalculado desde MP4 | 16 | 3/8 | 0,86 | 2,93 | 1,92 | 2,99 | 0,86 | 107,56 % |

Los pares que el analizador no puede calificar positivamente se conservan en el denominador total. Aun entre los 26 y 27 pares aptos, V obtiene cero. Tampoco resuelve el criterio anterior, más permisivo, en ninguno de los 39 ni los 32 pares. Ninguna de las cinco variantes logró un par semántico en ninguna vista de evaluación. Las referencias originales como respuesta pasan todos los pares aptos, y las intercambiadas o en blanco pasan cero. Esto comprueba la implementación del criterio, sin medir su acuerdo con una evaluación lingüística.

Se reagruparon clips por emisión y tema en una prueba secundaria. Hubo cinco pares de prueba de una única emisión, dos de acción, dos de negación y uno de pregunta. Los 19 de desarrollo provienen de cuatro emisiones. Los cinco modelos quedaron en cero en ambos grupos, frente a 5/5 y 19/19 con los textos de referencia. Los pares naturales pueden diferir en más de un rasgo. Estas recombinaciones y las 16 repeticiones desde píxeles no añaden videos independientes.

## Dependencia visual en generación libre

Se intercambia cada clip con el otro del mismo par, se ajusta además la duración del opuesto a la del destino, se anula la entrada manteniendo la longitud y se invierten los intervalos de 250 ms ya codificados. Se muestra F1 de contenido.

| V8 completa | Real | Opuesto | Opuesto a igual duración | Blanco | Inversión |
|---|---:|---:|---:|---:|---:|
| Prueba | 2,66 | 0,89 | 0,85 | 0,00 | 3,16 |
| Reserva | 2,02 | 1,50 | 1,18 | 0,00 | 2,00 |
| Prueba adicional | 2,57 | 2,76 | 3,10 | 0,00 | 2,80 |
| Seguimiento desde MP4 | 0,86 | 1,95 | 1,54 | 0,00 | 0,69 |

En prueba la entrada real supera al intercambio simple en 15 pares, empata en 18 y pierde en 6. En reserva hay 9 victorias, 14 empates y 9 derrotas. La ventaja media es frágil y se invierte en la prueba adicional. Invertir los intervalos conserva el movimiento interno de cada uno y parte del contexto ya codificado. No permite atribuir el resultado al orden lingüístico de las señas.

## ¿Puede elegir entre dos subtítulos conocidos?

Éste es un diagnóstico de asignación forzada. Se suministran los prefijos correctos de los subtítulos después de cerrar las predicciones libres. Se calcula la logprobabilidad media de los tokens de contenido de cada referencia para ambos videos. Gana la asignación con mayor media de los dos lados y un empate a 10⁻⁶ vale medio punto. Se exige al menos un token de contenido por lado. Queda afuera un par de la prueba y uno de la reserva. Un margen grande en un lado puede compensar un error en el otro.

| Panel | Pares útiles | B | P | T | Z | V |
|---|---:|---:|---:|---:|---:|---:|
| Prueba | 38/39 | 73,68 % | 75,44 % | 70,18 % | 73,68 % | 75,44 % |
| Prueba con negación | 20/21 | 83,33 % | 85,00 % | 78,33 % | 83,33 % | 80,00 % |
| Prueba con pregunta | 18/18 | 62,96 % | 64,81 % | 61,11 % | 62,96 % | 70,37 % |
| Reserva | 31/32 | 78,49 % | 78,49 % | 79,57 % | 79,57 % | 68,82 % |
| Prueba adicional | 13/13 | 58,97 % | 58,97 % | 56,41 % | 56,41 % | 61,54 % |
| Desarrollo | 45/46 | 66,67 % | 65,19 % | 71,11 % | 64,44 % | 62,22 % |
| Desarrollo adicional | 92/92 | 77,90 % | 77,90 % | 75,72 % | 77,54 % | 77,17 % |

Los dos subgrupos de prueba son exploratorios. Sus textos difieren en contenido además de la marca, y el indicador puede aprovechar esas otras diferencias. En sólo 13,33 de 38 pares de prueba y 9,33 de 31 de reserva, en promedio, V prefirió la referencia propia en **cada lado** según la comparación de cada texto entre ambos videos.

| Control de asignación de V | Prueba | Reserva |
|---|---:|---:|
| Original | 75,44 % | 68,82 % |
| Blanco conservando longitudes | 50,44 % | 50,54 % |
| Invertido | 73,68 % | 70,97 % |
| Opuesto ajustado a la duración original | 78,07 % | 75,27 % |
| Ambos ajustados a una duración común | 76,32 % | 67,74 % |
| Duración común y orden mezclado | 75,44 % | 67,74 % |
| Duración común y promedio temporal repetido | 58,77 % | 67,74 % |

Las tres últimas intervenciones son exploratorias. El promedio temporal conserva información agregada de movimiento. No equivale a filmar una pose inmóvil. Los intervalos ya contienen características procesadas y contexto. **La asociación depende en parte de la entrada visual, pero la sensibilidad al orden es escasa.** En reserva la tasa de acierto se conserva incluso con el promedio repetido. Un acierto de asignación no acredita la comprensión de un cambio de polaridad ni la traducción autónoma.

## Las seis intervenciones

1. **Preentrenamiento visual sin texto.** Se recorrieron 261.389 intervalos de 250 ms en bloques, seguidos de tres pasadas completas. Se reconstruyeron intervalos ocultos y se predijo movimiento en t+2 a partir de una vecindad hasta t+1. El centrado facial usa el clip completo. La prueba mide regularidad temporal dentro del clip, sin certificar predicción causal en vivo. Se usaron cuatro máscaras fijas por panel.
2. **Patrones recurrentes.** Se agruparon representaciones de 80 componentes en 160 prototipos mediante agrupamiento esférico. Se tomaron hasta 12 ventanas por clip. Cada prototipo apareció en al menos 16 de las 50 emisiones de entrenamiento, con mediana de 47. Son candidatos visuales recurrentes. Su correspondencia con señas individuales queda abierta.
3. **Composición.** Ocho distribuciones temporales aprenden sujeto, acción, objeto, cantidad, referente, negación, pregunta y relación. Se combinan sujeto y acción, acción y objeto, cantidad y referente. Las etiquetas provienen del análisis del español. Entre los 6.744 subtítulos había 916 con señales de negación y 610 con preguntas bajo este etiquetado de ajuste.
4. **Alineamiento débil.** Se puntúan 512 tokens frecuentes por intervalo y se aprende presencia por secuencia. Como diagnóstico posterior, al ocultar el intervalo de máxima activación la puntuación de soporte cayó en promedio 0,172 frente a 0,050 al ocultar otro a medio clip de distancia, en 303 casos de prueba. En 259 casos de reserva cayó 0,204 frente a 0,069. Se usaron tokens exclusivos de un lado del par y el mismo modelo eligió el máximo. No hay referencia temporal independiente ni prueba de límites de señas.
5. **Decodificación con evidencia.** Se aprendió una corrección de los puntajes del vocabulario y un término específico para el soporte local y global. El entrenamiento contrasta términos presentes y ausentes en otros clips. La generación libre usa los 2.502 tokens del decodificador. En el ajuste se conserva para cada prefijo el token objetivo, los 47 rivales más probables y la masa fija del resto. Es una aproximación a la pérdida completa una vez que el adaptador se aparta de la base. No se insertan palabras ni signos por reglas.
6. **Evaluación semántica.** Los contrastes y huellas se fijaron antes del entrenamiento. Se cerraron las hipótesis antes de leerlas contra sus referencias. El evaluador no actualiza los pesos y no se usó para elegir semilla, umbral ni época. La revisión se hizo automáticamente, sin convocar a personas.

### Qué mejora el preentrenamiento

Pérdida Smooth L1, donde menos es mejor. La primera referencia usa pesos iniciales y la segunda emite el promedio de entrenamiento usado para normalizar, estimado en el primer bloque de 500 clips. Ambas reciben las mismas máscaras que el modelo.

| Panel y tarea | Inicial | Promedio | Entrenado | Reducción frente al promedio |
|---|---:|---:|---:|---:|
| Prueba · reconstrucción | 0,45531 | 0,32104 | 0,14406 | 55,13 % |
| Prueba · movimiento posterior | 0,30887 | 0,16532 | 0,16002 | 3,21 % |
| Reserva · reconstrucción | 0,46414 | 0,33085 | 0,15804 | 52,23 % |
| Reserva · movimiento posterior | 0,33332 | 0,19341 | 0,18560 | 4,04 % |

La reducción de 48,19 % en movimiento posterior de prueba respecto de la inicialización aleatoria se reduce a 3,21 % al elegir la referencia constante. La señal más consistente está en la reconstrucción de movimiento oculto.

### Qué cambia al desactivar cada vía

Cada fila interviene los mismos pesos ya entrenados. No permite aislar el efecto de volver a entrenar sin ese componente. Quitar el preentrenamiento desactiva también los códigos de prototipos. Quitar la corrección por soporte corta asimismo la aportación local directa.

| Vía desactivada | F1 prueba | WER prueba | F1 reserva | WER reserva |
|---|---:|---:|---:|---:|
| Ninguna | 2,66 | 104,96 % | 2,02 | 103,03 % |
| Movimiento preentrenado y códigos | 2,88 | 103,55 % | 1,79 | 103,51 % |
| Sólo códigos | 2,77 | 104,45 % | 1,60 | 103,03 % |
| Composición de roles | 2,81 | 104,65 % | 1,87 | 102,47 % |
| Contribución local del alineamiento | 2,55 | 104,76 % | 1,31 | 103,12 % |
| Corrección explícita por soporte | 2,26 | 105,69 % | 1,38 | 102,21 % |

La contribución local y el soporte muestran una ventaja léxica en ambos paneles. Ninguna intervención produjo un par semántico correcto. El control Z sí se entrenó por separado, con las mismas secuencias, semillas y seis épocas de ajuste. Conserva la corrección básica entrenada por traducción sin usar las vías adicionales de V.

## Datos, entrenamiento y controles de integridad

- Se usó LSA-T de la revisión GloSL fijada en el repositorio. Las 6.744 secuencias de entrenamiento son las del manifiesto de V5, unas 17,98 horas. Se conservaron los 360 clips con RGB de V6 y V7. Los otros 6.384 aportan trayectorias sin RGB. A 16 Hz hay 1.035.430 muestras. Se verificaron las 6.744 huellas de pose. En los 360 clips compartidos coincidieron bit a bit las 505 columnas de geometría, movimiento y máscaras con el procesamiento anterior.
- Se comprobó la identidad de 838 MP4 distintos, 360 de ajuste, 414 de evaluación histórica y 64 nuevos. Hay 478 clips de evaluación únicos. Los 16 procesados de nuevo desde píxeles son repeticiones. La separación es por emisión entre entrenamiento, desarrollo y prueba. La reserva excluye coincidencias textuales, secuencias de ocho palabras y el tramo retransmitido conocido. El barrido de movimiento no confirmó copias en 23.040 cruces de los 64 clips contra los 360 de ajuste con RGB. Estas comprobaciones no descartan todas las retransmisiones posibles.
- En 477 secuencias de ajuste faltaron los puntos específicos de ambas manos durante todo el clip y en 25 faltó el rostro. En prueba fueron 21 de 78 clips sin seguimiento de manos y en reserva 18 de 64. Al restringir a pares con alguna mano en al menos la mitad de los fotogramas de cada lado quedan 17 y 13 pares, con F1 de V de 1,44 y 1,33 y cero pares semánticos. La ausencia de esos puntos no implica ausencia de RGB o de muñecas en el esqueleto.
- V y Z parten de P congelado. Se verificó la igualdad de los tensores de base, el módulo de movimiento compartido y los identificadores de vocabulario. El adaptador V contiene 376.696 parámetros. AdamW se aplicó en CPU, con lotes de 48 y seis épocas, tomando la última. V obtiene F1 de 39,58 en los 360 clips de ajuste con RGB, frente a 48,21 de T. En esos clips V resuelve exactamente uno de los 180 pares semánticos por semilla, con 65 pares aptos. Incluso el ajuste deja una brecha importante entre léxico y relaciones.
- La repetición de las entradas reales cambió el orden y el tamaño del lote sin alterar las salidas. Un segundo cálculo independiente, con la biblioteca estándar, verificó 600 series de métricas léxicas y de marcas. El recuento desde el ZIP reprodujo los resultados. Pasaron 223 pruebas automatizadas. Un MP4 procesado por la ruta de cámara produjo una hipótesis experimental y, sin la opción experimental, una abstención. No se ensayó una cámara física.

## Decisión y próxima prueba

Se rechaza la promoción de V8. El fallo está presente incluso en los contrastes temáticos que el analizador puede evaluar y en el criterio léxico más permisivo. El siguiente experimento debería exigir que dos mensajes sobre el mismo tema reciban traducciones correctas y diferentes, con una caída al desordenar el movimiento y sin una caída equivalente al variar la duración. Conviene demostrarlo primero en ajuste, controlando la tasa de falsos cambios en frases afirmativas, y después en emisiones aún no usadas. Esta versión no habilita validación humana.
