# SLT-LSA V25 · Qué pasa entre la seña de cantidad y la oración

**Decisión del 22 de diciembre de 2026**. La generación libre sigue sin ligar la cantidad con su unidad en los cuatro casos principales. No se habilitan subtítulos ni se inicia validación humana. Una edición con ejemplos del mismo programa recuperó tres asociaciones, pero su resultado se reprodujo al elegir la estructura por duración. Ninguna versión conservó el referente correcto en los originales de ese panel.

El [contrato](SLT_V25_PROTOCOL.md) quedó publicado antes de puntuar el panel. Se conocían los ejemplos, sus referencias y los fallos de V24. [El seguimiento de secuencias](SLT_V25_FOLLOWUP.md) y [el detector de referentes](SLT_V25_OBJECTS.md) son diagnósticos posteriores a esos resultados. No hay prueba independiente en esta ronda.

## Qué se utilizó

Se mantuvo TRAIN y se descartó cualquier toma dudosa. Se verificaron 26.110 cuadros de 83 videos candidatos, incluidos ejemplos de rondas anteriores. Veinte fallaron el control de continuidad, diez no se aprobaron por inspección o incertidumbre y uno se excluyó por brillo. Pasaron 52. La presencia de una sola persona durante cada toma no certifica identidad entre videos. Se trabajó con poses normalizadas a 16 Hz, sin audio, píxeles de rótulos ni texto como entrada de predicción. Los subtítulos son supervisión débil. No se usó DEV ni TEST.

Al buscar dos subtítulos completos iguales salvo por un cardinal en las 6.474 filas fuera de cuatro fuentes históricas se encontró una sola pareja. Ambas tomas fallaron el requisito de admisión y sus márgenes se tocan. La búsqueda no cubre todas las paráfrasis. Las 348 candidatas del inventario conservador previo a este barrido pertenecían a 37 grupos ya expuestos al entrenamiento de español. La posición del cuerpo, las ausencias de puntos y la duración todavía pueden identificar un programa.

## Generación libre y controles de cantidad

Se mantuvieron fuera del ajuste principal las dos emisiones de [V24](SLT_V24_RESULTS.md). La evaluación incluye cuatro objetivos, 64 controles sin las cantidades de interés y una toma multinumérica incluida sólo en los totales. La segunda extracción cubre los mismos cuatro objetivos, ocho controles y la toma multinumérica. Los aciertos de las primeras tres columnas exigen que las dos extracciones de una misma toma pasen. Los recuentos de errores corresponden a las 69 tomas de archivo.

| Sistema | Mención sin rival /4 | Cantidad única /4 | Vínculo correcto /4 | Controles con cifra sin respaldo /64 | Ediciones /682 |
|---|---:|---:|---:|---:|---:|
| V24 filtrada | 3 | 2 | 0 | 7 | 849 |
| V25 sin refuerzo léxico | 0 | 0 | 0 | 7 | 846 |
| V25 libre con refuerzo | 3 | 0 | 0 | 8 | 846 |
| V25 con edición restringida | 3 | 3 | 0 | 1 | 846 |

El generador se reajustó con 494 tomas y 2.212 tipos de token. La búsqueda libre refuerza las activaciones léxicas del par sin imponer un orden. Repitió el numeral en los tres casos con mención. El generador sin el refuerzo, ya obtenía las mismas 846 ediciones. La tasa de error supera el 100 % por las inserciones. Ninguna frase de archivo de la variante libre coincidió exactamente. La edición restringida retira cardinales y reinserta el par elegido. Reduce invenciones al coste de omitir las doce cantidades evaluables de los controles, también omitidas en la variante libre. No mejora la relación. Faltan términos de contenido del panel en el vocabulario. Una clase carece de evidencia de orden adyacente y la convención por defecto la coloca detrás del numeral, en orden contrario al esperado.

Al calibrar con 41 lecturas fuera de su emisión de ajuste, exigir acuerdo y un margen superior a 0,30 en cada lector retuvo cinco de nueve positivos con una alarma en 32 negativos. Es calibración. En archivo la salida parcial pasó de cuatro alarmas en 64 con el lector manual a una con el acuerdo, con tres de cuatro cantidades detectadas. Esta comparación es entre lectores, distinta del control de frases de la tabla.

Con ventanas débiles dadas y una emisión excluida cada vez, la unidad resultó correcta en 5/19, frente a mayoría 8/19, postura 7/19, duración 6/19, máscaras 4/19, mezcla 5/19, desfase 6/19 y permutación de etiquetas 6/19. Dos ventanas pertenecen a la única emisión de su clase. En cuatro tomas auxiliares se reajustaron ambos lectores y el clasificador de unidad sin su grupo. El acuerdo no produjo ningún par correcto y el lector manual produjo uno. La calibración del acuerdo y el orden comparten información de ajuste con dos de los ejemplos. No se usó esa prueba para cambiar el umbral.

## Edición con apoyo y sensibilidad a la señal

Con cinco apoyos de las mismas emisiones se excluyeron seis filas del panel por uso directo o cercanía. En las 63 restantes hay 58 controles, los cuatro objetivos y la toma multinumérica. En nueve se dispone de una segunda extracción. El editor puede copiar ocho de diez posiciones de una de las estructuras y una de dos de la otra. La segunda estructura omite el nombre específico del referente. Un acierto de vínculo no exige la frase completa.

| Edición | Vínculo conjunto /4 | Con referente /4 | Emisiones de texto /63 | Alarmas /58 |
|---|---:|---:|---:|---:|
| Apoyo local V25 | 2 | 0 | 4 | 1 |
| Secuencia V25-B | 3 | 0 | 3 | 0 |
| Detector de referentes V25-C | 3 | 0 | 3 | 0 |
| V25-C con estructura elegida por duración | 3 | 0 | 3 | 0 |
| V25-C con orden temporal invertido | 3 | 1 | 4 | 1 |

El umbral de distancia opcional de B rechazó las 63 tomas. C usa otro rechazo opcional, por margen del referente, que conservó las tres salidas. La reducción de alarmas con 60 abstenciones no demuestra una mejora de traducción. El control de duración conserva el lector visual del número y sólo elige la estructura por longitud. Invertir el orden produjo una coincidencia exacta que los originales no lograron.

C entrena tres detectores contra gestos vecinos y fondo. En cinco ventanas de apoyo, retirando una toma por vez y obligando a elegir, obtuvo 2/5 frente a 3/5 con postura fija. Una clase pierde todo el soporte. El referente esperado ocupó el segundo lugar en ambos miembros del par principal en ambas extracciones, detrás de la misma clase errónea. El máximo de uno de los referentes esperados cambió de ubicación entre extracciones. El orden de segundos candidatos se observó después de puntuar y no se usa para corregir la salida.

Ocultar los dedos en el tramo extendido del numeral eliminó los tres vínculos de B y C, mientras la supresión externa conservó los tres. En el par que comparte unidad, congelar el tramo local en su postura central, invertirlo o mezclarlo conservó los dos números en ambas rutas. El resultado atribuye al lector una dependencia de la configuración manual. Falta demostrar que la trayectoria cambia el significado. Intercambiar campos del editor únicamente prueba que éste puede sustituir palabras.

## Parada y reproducción

Las dos cantidades covarían con el referente y las tomas proceden de emisiones conocidas. Se cierra la selección sobre estos pares. El próximo experimento necesita material de una grabación sin exposición con referente, relación y unidad constantes al variar la cantidad, duraciones comparables y repeticiones equivalentes. También hace falta el contraste complementario con cantidad constante. Negación e interrogación continúan abiertas.

La rama contiene código y resultados agregados. Para ejecutar la investigación se necesitan los manifiestos, datos derivados, evaluador y pesos del paquete privado.

~~~bash
python -B gitref/tools/slt_lsa_cli.py v25 guard
bash runs25/private.sh
bash runs25/loop.sh
~~~

El control rechaza datos, pesos o decisiones distintos. Para reentrenar desde cero se usa una segunda copia sin el directorio de resultados V25. Las instrucciones de reproducción del paquete detallan versiones y verificaciones. La prueba general del repositorio completo pasó 586 casos. El evaluador textual privado pasó 20.
