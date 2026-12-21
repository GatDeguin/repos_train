# SLT-LSA V15 · Qué se conserva al cambiar de emisión

**Decisión del 21 de diciembre de 2026.** Integramos el filtro de movimiento en la interfaz experimental. Mantenemos V14 y V14-D como referencias de investigación. V15 no superó los criterios del [detector temporal](SLT_V15_PROTOCOL.md). V15-T reprodujo frases durante el ajuste y perdió el contenido al cambiar de emisión. La [prueba de generación](SLT_V15_TEXT_PROTOCOL.md) queda fuera de la interfaz. Siguen suspendidos los subtítulos automáticos y la validación humana.

## Generación libre en español

Dos redes recurrentes bidireccionales se entrenaron desde cero en las mismas 453 tomas, durante 48 épocas cada una, con semillas 15101 y 15102. Cada una estima la longitud del texto desde el movimiento y genera las palabras en paralelo. La entrada incluye la secuencia completa de ventanas de manos, rostro y cuerpo. No recibe subtítulos, nombres, marcas de corte, opciones de respuesta ni datos de la otra toma. Se promediaron las dos réplicas. Las hipótesis coincidieron al invertir el orden y cambiar el lote de 24 a 13. Se fijaron antes de incorporar las referencias de desarrollo.

| Medida de V15-T | Ajuste, 47 emisiones | Transferencia, 7 emisiones |
|---|---:|---:|
| Frases exactas, con signos de pregunta y texto normalizado | 300/453 | 0/134 |
| Errores de palabra sobre palabras de referencia, WER | 301/6.303 · 4,78 % | 2.105/1.998 · 105,36 % |
| F1 de palabras de contenido | 97,98 % | 1,30 % |
| F1 de bigramas | 93,68 % | 0,26 % |
| Pares estrictos de negación | 88/94 · 91 elegibles | 0/21 · 21 elegibles |
| Pares estrictos de pregunta | 47/49 · 47 elegibles | 0/9 · 9 elegibles |
| Salidas sin palabras | 0 | 1 |

El denominador total conserva los pares sin referencia suficiente. Un acierto estricto exige que las dos frases se parezcan más a su propia referencia que a la opuesta en F1 de bigramas, que la marca aparezca en el lado correcto y que se conserve una negación con su palabra siguiente o un bigrama dentro de la pregunta. Es un criterio léxico. Las parejas pueden diferir también en tema o acción. La WER incluye inserciones y puede superar el 100 %. Los errores se calcularon aun cuando faltaba texto.

En transferencia, el generador produjo marcas de negación en 27 tomas que carecían de ellas según la referencia y preguntas completas espurias en 20. No coincidió ninguna de las 32 menciones numéricas escritas con dígitos, incluidas posibles fechas. La medición sobre ejemplos vistos sólo muestra capacidad de reproducir el ajuste.

| Control de transferencia | F1 de contenido | WER | Diferencia de F1 a favor del video original, en puntos, IC 95 % |
|---|---:|---:|---:|
| Video original | 1,30 % | 105,36 % | — |
| Cuadros mezclados en cada ventana | 0,41 % | 130,38 % | +0,89 [0,09 a 2,49] |
| Secuencia invertida | 1,05 % | 106,56 % | +0,25 [−0,19 a 0,85] |
| Cuadro central repetido | 0,11 % | 112,46 % | +1,20 [0,60 a 2,61] |
| Señal nula de la misma duración | 0,11 % | 112,46 % | +1,20 [0,60 a 2,61] |
| Salida de otra toma de la misma emisión, rotada por duración | 1,00 % | 110,91 % | +0,31 [−0,78 a 2,13] |

La WER puntual bajó frente a cada control. La ventaja en contenido frente a la inversión o la rotación es incierta y ningún par superó el criterio. El resultado no demuestra comprensión del cambio de significado. La rotación mide la correspondencia entre frases y tomas, sin modificar el video.

### Cuánto explica el vocabulario

El vocabulario de ajuste contiene 2.119 símbolos. De las 1.998 palabras de las referencias de desarrollo, 533 quedaban fuera. Esto impone al menos un 26,68 % de error con este vocabulario cerrado y esta tokenización. Sólo seis referencias podían escribirse completas.

En un análisis posterior al cierre, esas seis frases sumaron 20 palabras y 44 ediciones, con cero coincidencias exactas. También comprobamos qué combinaciones locales estaban disponibles. Cada fila cuenta tomas con al menos una combinación de ese tipo y acierto si reaparece en el lugar exigido. Las filas se superponen.

| Contenido exigido | Ambas palabras conocidas | Ya aparecieron seguidas en el ajuste |
|---|---:|---:|
| Negación y palabra siguiente | 0/19 | 0/11 |
| Dos palabras consecutivas dentro de la pregunta | 0/9 | 0/6 |

Incluso estas combinaciones fallaron. La muestra es pequeña y la posición de la negación en español puede diferir de la LSA. Quedan abiertas la asociación entre movimientos y palabras, la alineación y la composición. El diagnóstico no respalda que ampliar el diccionario baste para solucionar el problema.

## Detección antes de generar texto

El detector se entrenó por separado. En TRAIN se evaluaron cinco rotaciones, con tres pliegues de ajuste, uno de calibración y uno de evaluación por grupo de emisiones. En DEV se promediaron los márgenes de los cinco modelos congelados. Se usaron 6.786 ventanas de 1,5 s en TRAIN, con paso de 0,5 s y una última ventana alineada al final. Cada ventana aporta 406 variables. La pérdida recibe una etiqueta por toma. No se le indica dónde está la marca. Los umbrales se fijaron en calibración. Todas las decisiones son forzadas, independientemente del filtro de calidad.

| Panel y marca | Modelo | Exactitud balanceada | Aciertos positivos | Falsas alarmas | Pares ordenados | Ambos lados correctos |
|---|---|---:|---:|---:|---:|---:|
| TRAIN · negación | V14 | 59,38 % | 54/123 | 83/330 | 63/94 | 32/94 |
| | V14-D | 59,78 % | 55/123 | 83/330 | 61/94 | 34/94 |
| | V15 | 56,69 % | 50/123 | 90/330 | 60/94 | 22/94 |
| TRAIN · pregunta | V14 | 59,72 % | 23/72 | 46/368 | 26/49 | 11/49 |
| | V14-D | 62,09 % | 27/72 | 49/368 | 29/49 | 10/49 |
| | V15 | 56,67 % | 19/72 | 48/368 | 27/49 | 9/49 |
| DEV · negación | V14 | 62,87 % | 14/23 | 39/111 | 11/21 | 9/21 |
| | V14-D | 59,87 % | 12/23 | 36/111 | 11/21 | 8/21 |
| | V15 | 60,77 % | 12/23 | 34/111 | 13/21 | 8/21 |
| DEV · pregunta | V14 | 59,58 % | 3/9 | 17/120 | 6/9 | 2/9 |
| | V14-D | 60,42 % | 3/9 | 15/120 | 6/9 | 2/9 |
| | V15 | 45,83 % | 0/9 | 10/120 | 8/9 | 0/9 |

La exactitud balanceada promedia sensibilidad y especificidad. Se excluyeron 13 etiquetas de pregunta desconocidas en TRAIN y cinco en DEV. El detector dio mayor puntaje a la toma interrogativa en ocho de nueve pares de DEV, pero ninguna de las nueve preguntas superó el umbral. Quitar la información de cara y cabeza también ordenó ocho de nueve. Sólo cuatro emisiones aportan pares por eje. No se alcanzaron los 100 pares y diez grupos previstos para confirmar la ordenación. No se recalibró sobre estos ejemplos.

En TRAIN, la caída de aciertos bilaterales de negación respecto de V14 fue de 10,64 puntos porcentuales, con intervalo del 95 % de −20,99 a −1,94. Se ganaron siete pares y se perdieron 17. En nueve de las pérdidas el detector marcó ausencia en ambos lados del par. En otras ocho marcó presencia en ambos lados. Mover el umbral global en una dirección no corrige ambos errores.

### Localización en el tiempo

En las 56 tomas históricas de negación, se tomó el centro de la ventana de máximo puntaje sin entregar el recorte al modelo. El subtítulo da un intervalo aproximado, con posible desfase respecto del gesto.

| Condición | Máximo dentro del intervalo | Detección y localización simultáneas |
|---|---:|---:|
| V14 | 27/56 | 11/56 |
| V15 | 29/56 | 11/56 |
| Media de ventanas | 30/56 | 12/56 |
| Cuadros mezclados | 27/56 | 27/56 |

V14-L había logrado 22/56. Una ventana uniforme alcanza en expectativa 44,49 %. La diferencia de localización de V15 frente a V14 fue de +3,57 puntos, con intervalo de −8,51 a +15,69. El recuento conjunto posterior al cierre ganó tres casos y perdió tres. La mezcla disparó la marca en las 56 tomas, todas positivas. La evaluación conjunta por sí sola favorece disparar siempre. En 42 casos con dos cortes ya dados, la preferencia fue correcta en 21 y coincidió con la posición en 14 controles sin marca. El intervalo de la diferencia abarca cero.

De 72 tomas con pregunta, sólo dos tenían tiempos que permiten contrastar una pregunta completa con otro segmento. V14 y V15 localizaron una. Elegir siempre el final acierta ambas. Esta prueba no distingue la señal interrogativa de la posición.

## Mejora incorporada en la interfaz

Repetir una imagen produce pequeñas variaciones de las coordenadas estimadas por MediaPipe Holistic. El nuevo filtro mide movimiento sostenido de manos, nariz y rostro en intervalos de 250 ms. Se calibró en 16 grupos. Las tres condiciones de cada fila de prueba proceden de los mismos 20 videos de otros grupos y se procesaron desde píxeles con seguimiento reiniciado. Se cuentan las ventanas de dos segundos que el sistema dejó pasar.

| Condición | V14 | Interfaz V15 |
|---|---:|---:|
| Movimiento real | 20/20 | 20/20 |
| Fotograma repetido | 20/20 | 0/20 |
| Fotograma con desplazamientos sintéticos de hasta dos píxeles por eje | 20/20 | 0/20 |

En una extensión decidida después, los ocho grupos restantes dieron 8/8, 0/8 y 0/8 con el mismo umbral. La interfaz conservó las 453 tomas de ajuste y las 134 de desarrollo previamente admitidas. El filtro sólo informa movimiento observable. No mide si se está señando ni si el mensaje es correcto. Falta comprobar una webcam física con iluminación variable y personas quietas.

## Alcance y reproducción

- Se mantuvieron 453 tomas individuales de 47 emisiones de LSA-T, agrupadas en 44 grupos de TRAIN. Se procesaron 59.866 muestras de pose a 16 Hz. El criterio de un solo señante se aplicó a cada toma completa. No se estableció la identidad de la persona entre grabaciones.
- Se examinaron 301 videos de ocho emisiones históricas de desarrollo, con 79.033 cuadros. Pasaron 199 el control automático, 138 la inspección visual adicional del asistente sin puntajes y 134 la continuidad del seguimiento. Quedaron siete emisiones, 17 min 50 s y 17.119 muestras. Un rostro omitido por el detector o una aparición breve entre vistas sigue siendo una posible fuente de error. No se incorporaron videos grupales.
- Las emisiones se separaron de TRAIN. Se excluyeron referencias exactas o con cinco palabras consecutivas iguales a las de TRAIN y se verificó que no coincidieran las huellas de archivos. No se descartan recortes reemitidos. Los pares comparten emisión y etiqueta del otro eje, no se solapan en el tiempo y la razón de duraciones es como máximo 1,25.
- Las emisiones de DEV ya se habían investigado. Fuera de cinco listas históricas quedaron 48 tomas, sin positivos conocidos. V15 produjo 17/48 falsas alarmas de negación y 3/47 de pregunta. Al excluir además dos planes anteriores quedaron 39 tomas, con 13/39 y 3/38 falsas alarmas. Son subconjuntos anidados. No se abrió TEST ni se realizó validación humana.
- Los intervalos se obtuvieron mediante 5.000 remuestreos por grupo o emisión. Las ventanas y las semillas no aumentan el número de grabaciones independientes. La comparación es exploratoria. Se verificaron los pesos del detector al repetir el ajuste y se reconstruyeron métricas desde las predicciones en una segunda implementación. Los controles de duración, disponibilidad, etiquetas permutadas, manos, rostro, orden y señal nula se conservan con el material privado.

El [código y las órdenes de reproducción](../tools/slt_lsa/README.md#slt-lsa-v15) separan la medición experimental del uso en cámara. Los videos, tensores, referencias, predicciones individuales y pesos quedan fuera del repositorio público.

**Siguiente decisión.** Antes de ampliar el generador, medir si una unidad visual recurrente permite recuperar contenido conocido en otra emisión por encima de duración, disponibilidad de puntos, tópico y reasignación del video. Exigir que se conserve el núcleo de la frase al cambiar la marca, primero en desarrollo y después en una grabación reservada. El resultado actual no habilita mostrar traducciones.
