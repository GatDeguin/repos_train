# V19 · Comparar dos ejecuciones de una oración en LSA

21 de diciembre de 2026 · [Protocolo principal](SLT_V19_PROTOCOL.md) · [Extensión V19-C](SLT_V19_CONTENT.md) · [Antecedente V18](SLT_V18_RESULTS.md) · [Código y uso](../tools/slt_lsa/README.md#slt-lsa-v19)

**V19 reconoce tres fórmulas de una misma serie en emisiones distintas. Confunde siete de ocho cambios de contenido.** La mejora sobre V18 en las fórmulas es pequeña e incierta. Se conserva V17 como referencia de estabilización y V18 como comparador. Ninguna variante se habilita para traducir ni se inicia validación humana.

## De la búsqueda a la prueba

En 7.645 registros de TRAIN y DEV de LSA-T se buscaron repeticiones literales y formulaciones próximas. El filtro inicial por metadatos dejó 2.627 registros y 25 textos normalizados repetidos. Se examinaron 152 candidatos, 30 con antecedentes y 122 videos nuevos. De estos últimos, 81 pasaron el barrido automático, 62 también la revisión visual y 58 el control de pose. Tres comparaciones de noticias resultaron ser reemisiones casi idénticas y se descartaron.

El plan principal fijó 22 tomas, con una única persona visible señando por toma completa. En 3.265 cuadros hubo una detección de rostro en 3.259 y ninguna en seis. Se comprobó la continuidad con vistas de las tomas. No se detectaron copias en las 231 comparaciones de sus intervalos interiores. No se estableció identidad común entre videos. Se mantuvo TEST cerrado.

Los subtítulos aproximan la función y el contenido inmediato. En 14 tomas de siete emisiones hay seis bienvenidas al mismo programa, cinco presentaciones con el mismo nombre y tres despedidas. De los 83 pares entre emisiones, 28 conservan la fórmula y 55 cambian de función. En los 28, la diferencia de trayectoria de las muñecas tras alinear el tiempo supera la referencia de comparar muestras alternas de una misma toma. Las medianas son 0,284 y 0,136 separaciones de hombros. Este control no separa expresión, variación lingüística y error de seguimiento.

## Entrenamiento y resultados

V17 y V18 originalmente detectaban negación y pregunta. Se reentrenaron sus representaciones con dos semillas y 36 épocas sobre 216 tomas de 25 grupos, excluyendo las emisiones evaluadas y grupos vinculados. A las tres versiones se les ajustó el mismo comparador logístico de distancias por canal. V19 usa trayectorias de nariz, codos, muñecas y antebrazos respecto de los hombros, normalizadas a 64 pasos. No recibe duración, texto, audio, dedos ni máscaras como atributos. El corte temporal inicial procede de los subtítulos.

En cada una de las 21 particiones se excluyeron las dos emisiones del par y se ajustó sólo con TRAIN. La segunda extracción procesó todos los cuadros originales antes de muestrear a 16 Hz, sin modificar pesos ni umbrales. La exactitud equilibrada es el promedio de las tasas de acierto en equivalencias y cambios. El desafío de tema tiene ocho pares adicionales, todos con cambio.

| Representación | Equivalencias de archivo | Cambios de función de archivo | Equilibrada de archivo | Equilibrada al reextraer | Cambios de tema, archivo / reextracción |
|---|---:|---:|---:|---:|---:|
| V17 reajustada | 21/28 | 53/55 | 85,68 % | 83,90 % | 6/8 · 3/8 |
| V18 reajustada | 23/28 | 55/55 | 91,07 % | 88,38 % | 8/8 · 8/8 |
| V19 | 24/28 | 55/55 | 92,86 % | 92,86 % | 1/8 · 1/8 |

V19 recuperó 11 de 12 repeticiones literales y 13 de 16 variantes de redacción. En los 33 pares que comparten la única emisión de DEV acertó 9/11 y 22/22. En nueve bloques con las mismas dos funciones en dos emisiones acertó a la vez las cuatro relaciones en siete bloques, frente a tres de V17 y cuatro de V18 en archivo. Quitar una muestra de inicio por redondeo en 14 de las 22 tomas mantuvo las 91 decisiones de V19 en ambas rutas, incluidos los errores.

La ventaja de V19 en archivo fue de 7,18 puntos sobre V17 y 1,79 sobre V18. Al remuestrear emisiones, los intervalos descriptivos centrales del 95 % fueron de −11,54 a +20,97 y de −15,00 a +16,67 puntos, respectivamente. Hubo 4.998 remuestreos con ambas clases de 5.000. Con siete emisiones y pares compartidos, la superioridad es incierta. La ventaja sobre V18 al reextraer fue 4,48 puntos. Ambas quedaron debajo del mínimo fijado de cinco puntos.

## Qué explica el acierto

En archivo, duración sola dio 61,17 %, cobertura manual 86,36 %, postura media 78,38 %, tiempo mezclado 67,27 % y pesos uniformes 88,38 %. Una comparación posterior de sólo dos muñecas con alineación temporal alcanzó 90,16 %. En las 192 asignaciones de etiquetas posibles dentro de las emisiones, repitiendo los ajustes de V19, sólo la original alcanzó 92,86 % en cada ruta. Las medianas fueron 49,58 % y 50,49 %. Es un control exploratorio de la asociación entre movimiento y fórmula en esta selección.

Se repitió el análisis quitando además del ajuste de pares la familia entera de una de las dos tomas. Se evaluaron 53 comparaciones que incluyen una bienvenida, 50 con presentación y 32 con despedida. Una partición de bienvenida se quedó sin cambios de entrenamiento y se excluyeron tres casos. Los cambios participan en dos reservas. Cada familia recibe igual peso en este diagnóstico posterior.

| Representación | Familia omitida, archivo | Familia omitida, reextracción |
|---|---:|---:|
| V17 reajustada | 63,20 % | 62,00 % |
| V18 reajustada | 68,74 % | 69,77 % |
| V19 | 88,35 % | 87,77 % |
| Misma geometría con pesos uniformes | 88,85 % | 89,43 % |

Con la familia disponible en el ajuste, V19 daba 94,29 % en los mismos subconjuntos y con la misma ponderación. La caída supera cinco puntos. La geometría conserva información útil, pero aprender pesos por canal no supera la comparación uniforme en este control.

## Cambiar el contenido sin cambiar el comienzo

V19 confundió las dos comparaciones más próximas. Los ocho aciertos de V18 también los obtiene una respuesta constante de cambio. En 11 tríos históricos de 33 tomas adicionales, V19 ordenó las dos distancias según la referencia en 5/8 de TRAIN y 2/3 de DEV. En DEV, mezclar el tiempo dio 3/3. V19 no acertó ambas decisiones simultáneamente en ningún trío de DEV.

Tras observar esos resultados, V19-C combinó V19 con V18 en la toma entera y su tramo final, y agregó cambios temáticos elegibles al ajuste. Obtuvo 96,43 % en archivo y 91,07 % al reextraer. Con la misma combinación sin agregar los cambios obtuvo 94,64 % y 92,86 %. Ambas variantes reconocieron los ocho cambios de tema en las dos rutas y ordenaron 0/3 tríos de DEV. Agregar esos ejemplos recuperó una equivalencia en archivo y perdió una al reextraer.

Se reservaron cuatro tomas de agradecimientos con y sin despedida. Para esta prueba se excluyeron juntas sus cuatro emisiones de todo ajuste, aunque otras tomas de esas emisiones ya figuraban en otros paneles. Se conservaron los márgenes de video por la brevedad de una toma. En ambas rutas V19-C declaró los seis pares distintos, con 0/2 equivalencias y 4/4 cambios. V19 logró 1/2 y 1/4. La duración sola acertó 6/6. El panel no permite separar el contenido de la duración.

**Decisión.** Conservar los diagnósticos y buscar contrastes con igual construcción, duraciones solapadas y ambos resultados posibles. Para demostrar un movimiento que modifica el significado todavía falta localizarlo, comprobar que la intervención cambia sólo la información pertinente y reproducirlo en grabaciones independientes con español generado desde la señal visual.
