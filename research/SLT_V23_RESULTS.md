# SLT-LSA V23 · Qué gesto afecta la respuesta y qué llega al español

**Dictamen.** Se encontró una secuencia manual que modifica la decisión de un clasificador en una toma. No se demostró que esa secuencia cambie el significado, que distinga una variación expresiva o que produzca la diferencia adecuada en español. Se mantiene deshabilitada la traducción de uso público y se detiene el ajuste de esta familia sobre el mismo contraste.

[Protocolo de lectura y transferencia](SLT_V23_PROTOCOL.md) · [Exclusión técnica previa](SLT_V23_REVIEW.md) · [Prueba posterior en una toma](SLT_V23_SENSITIVITY.md)

## Alcance de los datos

Se usó TRAIN de LSA-T, con una persona visible por toma según los controles disponibles. No se certificó una identidad común entre grabaciones. Los modelos reciben poses, sin audio, OCR, subtítulos ni lista de respuestas de prueba. El lector recibe intervalos delimitados por tiempos del subtítulo y el generador procesa cada clip completo. Falta demostrar segmentación automática del flujo. No hubo validación humana ni acceso a DEV o TEST en el experimento.

Se revisaron 134.647 cuadros de 568 tomas históricas por cambios de luz y contraste. Un examen previo de continuidad y duplicación en 77 tomas cubrió 11.707 cuadros y 648 pares. Las dos preguntas con una transición blanca interior quedaron fuera del ajuste. Una pertenecía al único contraste principal entre definición y obtención del mismo objeto. Se retuvo su salida para auditoría. El máximo de similitud local entre las dos tomas con fundido cayó de 0,893 a 0,303 al excluir la transición. Para el generador se vetaron conservadoramente las 27 alertas del barrido completo, incluso en los márgenes. Dos alertas adicionales del panel del lector estaban estrictamente fuera de sus intervalos.

En paralelo se revisaron 118 videos nuevos y 18.008 cuadros. Se apartaron 26 tomas breves de 18 emisiones para uso posterior. Otras tres de una emisión ausente del banco se reservaron para traducción. Sus referencias se abrieron después de sellar las predicciones. Es una sola unidad de reserva y carece del contraste de intenciones. Los paneles históricos ya estaban expuestos a la investigación.

## Lectura de tres intenciones y localización

Se excluyó cada grupo completo del ajuste de sus predicciones. En 15 grupos quedaron 8 definiciones, 7 procedimientos y 4 causas. Las dos extracciones proceden de los mismos videos. V17 usa sus medidas estables con el mismo clasificador, soporte y reloj. V23 incorpora trayectorias locales con signo y agrupa puntajes de ventanas por toma. Hay dos inicializaciones por representación y grupo.

| Aciertos en 19 tomas | Seguimiento de archivo | Seguimiento cuadro a cuadro |
|---|---:|---:|
| V17 adaptado | 4 | 3 |
| V23 | 6 | 4 |
| Sólo duración | 10 | 10 |
| Sólo extremos | 8 | 7 |
| Postura sin orden | 4 | 4 |
| Disponibilidad de puntos | 6 | 7 |
| Energía | 3 | 3 |
| V23 con cuadros mezclados | 4 | 6 |
| V23 con inversión completa | 3 | 5 |
| V23 con imagen fija | 5 | 5 |
| V23 con entrada vacía | 4 | 4 |

La exactitud media por grupo fue 30 % y 20 % para V23. Los intervalos descriptivos del 95 % frente al azar uniforme fueron de −23,3 a +16,7 y de −30,0 a +6,7 puntos porcentuales en 10.000 remuestras por grupo. Frente a V17 fueron de −26,7 a +40,0 y de −16,7 a +23,3. La incertidumbre y la ventaja de duración impiden declarar una mejora. En cuatro preguntas breves hubo 2 y 1 aciertos de intención. En **0 de 19** se cumplieron simultáneamente acierto inicial, estabilidad de la localización y caída positiva del margen mayor que la del control en ambas extracciones e inicializaciones.

## Un segundo de movimiento bajo intervención

Se eligió el tramo por el margen de la clase estimada. Luego se eligió el caso para explorar por el efecto observado. Al abrirse ambas manos con las palmas hacia arriba y volver a una forma angular, la inversión temporal cambió el promedio de los dos ajustes de definición a procedimiento. Cada ajuste por separado mantuvo su clase, con uno equivocado de inicio. El control disjunto de igual longitud fue el de actividad de muñecas más cercana. Su actividad media fue 0,087 frente a 0,0595 en la ventana elegida. La diferencia residual es considerable.

Con 32 inicializaciones adicionales y el mismo video, 16 acertaron de entrada en ambas extracciones. En 4 cambió la clase con la inversión y se conservó con el control. En 13 se volvió a localizar un tramo con solapamiento mínimo de 0,5. En 17 la caída de margen superó la de las 26 ventanas disjuntas. Ninguna reconoció ambas formulaciones de definición en las dos extracciones. Las dos formulaciones difieren también en un modificador.

En el análisis posterior por región, invertir los 20 puntos relativos a la muñeca de la mano que se ve a la izquierda produjo el cambio controlado en 11 de 32 ajustes. Invertir sólo la posición de su muñeca en la pista de mano dio 0 y la configuración de la otra mano dio 1. Los puntos relativos mezclan forma, orientación y proyección. Una inversión parcial puede producir desacoples anatómicos. Al exigir además estabilidad ante cuatro alteraciones locales del ritmo de hasta dos muestras, con extremos y orden preservados, quedaron 2 de los 4 cambios de la secuencia corporal completa. Estas pruebas son exploratorias y reutilizan las mismas 32 semillas.

Se buscó la configuración local en las otras 540 tomas sin alertas, con ventanas de 12, 16 y 20 muestras. En 533 hubo visibilidad suficiente. Cuatro de los cinco vecinos más cercanos carecían de pregunta en su subtítulo. El primero también ganó con el patrón invertido. La segunda definición del objeto ocupó el lugar 334 para el patrón elegido y el segundo para el control. El parecido en dos dimensiones puede recoger postura o contexto compartido. No identifica por sí mismo la función lingüística.

## Traducción libre y revisión del error

Se ajustaron cinco generadores con exclusión de grupo y un sexto para las tres tomas de reserva. Los puntajes de palabras, longitud y posición se obtienen por regresión sobre similitudes visuales. Un haz combina esos puntajes con transiciones entre palabras del ajuste. El vocabulario de cada ajuste es cerrado. El generador no recibe la clase del lector. Se transfieren las ventanas seleccionadas a sus entradas para comprobar si la intervención cambia las dos respuestas en la dirección prevista.

| Sistema en 59 tomas sin alertas | F1 medio de contenido | WER |
|---|---:|---:|
| V21 | 3,59 % | 118,14 % |
| V21 sólo duración | 5,14 % | 99,23 % |
| V22 por palabras | 3,87 % | 100,00 % |
| V22 por piezas | 0,94 % | 102,55 % |
| V23 | 1,37 % | 105,75 % |
| V23 con mezcla | 2,54 % | 140,87 % |
| V23 con inversión | 3,63 % | 106,13 % |

V21 y V22 excluían pliegues mayores y preceden al filtro de fundidos. Es una comparación de sistemas. La señal real de V23 perdió en F1 frente a la mezcla en cada uno de los cinco grupos. Emitió texto en todos y obtuvo cero coincidencias exactas. Las inserciones pueden llevar WER por encima de 100 %. En 53 faltaban términos del vocabulario. Fallaron también las seis referencias expresables, incluidas cuatro preguntas breves. Se perdieron los vínculos evaluados de negación con la palabra siguiente.

En las nueve tomas focales, dos con alerta y siete sin ella, hubo cero equivalencias completas con la rúbrica congelada en cada extracción. Ninguno de los cinco contrastes entre preguntas breves acertó ambos lados. En la reserva se registraron 0 de 3 exactas, F1 de 3,56 % y 91 ediciones sobre 89 palabras. Se reprodujeron las 320 hipótesis principales y de control desde los seis modelos. Un segundo recuento confirmó los totales.

## Siguiente decisión

El comando de control detiene el ciclo en la búsqueda de pares continuos. El próximo contraste necesita dos intenciones sobre el mismo objeto, una segunda realización natural del mismo pedido con variación de ritmo o expresión y una grabación completa reservada. Las expresiones necesarias deben estar representadas en el ajuste. La misma apertura en afirmaciones y preguntas aporta controles negativos útiles. El filtro se fija antes de puntuar y ningún resultado de este ciclo habilita traducción en cámara.
