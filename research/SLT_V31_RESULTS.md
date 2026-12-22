# SLT-LSA V31 · Resultado del 22 de diciembre de 2026

**No se demostró el cambio de significado. Se rechaza V31 para subtitular.** No se abrió validación con personas. Se mantienen el especialista histórico y la abstención de la aplicación. Hay dos problemas separados. No se encontró un par natural que aislara un atributo. Aun evaluando cada toma por separado, el sistema no recuperó ninguna oración interior y aumentó la cantidad de negaciones sin correspondencia en el español publicado.

## Alcance y orden del ensayo

- El [protocolo](SLT_V31_PROTOCOL.md), el [cierre de los modelos](SLT_V31_LOCK.md) y el [cierre de las consultas](SLT_V31_BLIND.md) preceden a esta evaluación. Hubo dos ejecuciones en orden opuesto, idénticas en predicciones y curvas. La copia de inferencia carecía de las referencias nuevas. El localizador se entrenó desde cero con dos semillas y dos réplicas de control. Sobre el generador histórico se eligió la mejor de cuatro intensidades positivas en desarrollo. Todas quedaron por debajo de dejarlo como estaba.
- Se reutilizaron 486 fragmentos de LSA-T TRAIN y 583 intervalos de 21 guías. Se exigieron al menos dos archivos de ajuste y tres ejemplos por clase local. Dos archivos pueden ser dos recortes de una emisión. Se conservaron 599 clases con perfiles distinguibles. El desarrollo utilizó siete grabaciones históricas. V29-E retuvo sus cuatro aperturas históricas y no emitió ninguna en el nuevo material. Las ocho emisiones de DEV tenían exposición textual anterior. TEST no se abrió en este ciclo.
- Se admitieron cinco videos ajenos al ajuste y a los inventarios previos revisados. Se decodificaron las tomas y se inspeccionaron alertas y muestras visuales sin usar puntajes del traductor. Una persona visible por archivo, sin relevos detectados. Se dejaron fuera los fundidos y créditos externos sin personas. Dos candidatos con fondo vacío interior se descartaron completos. Las cinco tomas suman 12.971 cuadros activos y 432,79 s. No se encontraron cuadros idénticos del recorte central con las tomas comparadas de V28 y V30 ni entre videos. Esto no excluye reediciones, ni acredita independencia de sesión o identidad.
- Son cuatro textos poéticos y un capítulo narrativo de una sola colección en LSA. El español es paralelo, con 21 intervalos editoriales. No está validado como transcripción literal ni como alineación de señas. Se taparon los rótulos antes del rastreo, lo que puede ocultar parte de una mano. El modelo recibió poses y propuso sus ventanas sin audio, opciones ni tiempos editoriales. Se evaluó generación dentro de un vocabulario de 3.603 palabras. No se evaluó conversación espontánea, cámara en vivo ni transferencia entre personas.
- No hubo candidatos con una edición y dos palabras de contenido compartidas entre 543 pares de oraciones de al menos cuatro palabras. Una auditoría ampliada incluyó 635 comparaciones de cualquier longitud, cero con una sola edición. El analizador morfosintáctico halló tres con algún lema verbal común y ninguna con ese verbo y un mismo argumento nominal en igual función. Es un filtro incompleto de paráfrasis. No hay denominador para dar una tasa de éxito bilateral.

## Comparación en exactamente las mismas cinco tomas

La WER se calcula por distancia de edición sobre palabras y puede superar el 100 % por las inserciones. Las dos primeras columnas promedian dando el mismo peso a cada video. La tercera agrega todas las ediciones sobre 432 palabras. F1 cuenta coincidencias de contenido con multiplicidad, sin imponer orden. Se midieron por separado las oraciones completas en orden, con la primera y la última excluidas por toma y sin distinguir mayúsculas ni puntuación.

| Condición | WER media | F1 medio | Ediciones | Oraciones interiores exactas | Marcas negativas adicionales |
|---|---:|---:|---:|---:|---:|
| V30 | 130,33 % | 0,68 % | 521 | 0/31 | 11 |
| V31 | 123,45 % | 4,08 % | 521 | 0/31 | 61 |
| V31 con etiquetas del localizador reasignadas | 124,05 % | 3,78 % | 511 | 0/31 | 58 |
| V31 con movimiento invertido | 125,53 % | 3,59 % | 496 | 0/31 | 60 |
| Generador sin señal visual | 95,59 % | 0,00 % | 411 | 0/31 | 0 |

V31 redujo la WER en dos de cinco tomas. Al excluir la más corta, la WER media pasa de 117,23 % en V30 a 121,55 % en V31. La WER conjunta es idéntica, 120,60 %. La condición sin señal produjo menos de la mitad de palabras que V31 y tampoco tradujo una oración. Sólo una hipótesis de V31 prefirió su propia referencia a las otras cuatro simultáneamente en WER y F1. En el único capítulo narrativo V30 y V31 tuvieron respectivamente 91,18 % y 92,16 % de WER. V31 reprodujo 0 de 3 oraciones interiores y agregó 14 marcas negativas.

V31 recuperó 9 de 233 apariciones de palabras de contenido. De las 288 emitidas, 279 quedaron sin correspondencia literal, frente a 195 de 197 en V30. Esto señala riesgo de agregados y no demuestra que cada sinónimo sea una invención. Aparecieron 55 instancias de «no» y seis de otros marcadores negativos sin contraparte textual explícita. Ninguna de las cuatro preguntas se recuperó por sus palabras. El generador elimina la puntuación y no representa directamente la modalidad. No hubo cifras arábigas. La lista de numerales incluye artículos ambiguos y no acredita recuentos semánticos. No se demostró conservación de referentes. El filtro se abstuvo en las 63 ventanas. Con cero emisiones aceptadas, la fidelidad condicional es indefinida.

## Movimiento y localización

| Señal | Máximo en intervalo compatible | Además en primer lugar | AUC media por toma |
|---|---:|---:|---:|
| V30 | 10/40 | 1/40 | 0,459 |
| V31 | 6/40 | 2/40 | 0,512 |
| Etiquetas reasignadas | 16/40 | 2/40 | 0,562 |
| Secuencia invertida | 10/40 | 2/40 | 0,451 |
| Orden aleatorio | 6/40 | 0/40 | 0,487 |

Las 40 búsquedas corresponden a palabras presentes en algún intervalo y ausentes en otro de la misma toma. No son observaciones independientes. La expectativa según duración uniforme fue de 11,69 aciertos de ubicación. Ningún primer puesto correcto se mantuvo simultáneamente en ambas semillas y ambos rastreos. En desarrollo se había pasado de 10 a 15 primeros puestos correctos sobre 265, mientras el AUC bajaba de 0,595 a 0,564.

Se invirtieron 15 tramos de 1,44 s elegidos visualmente y 15 tramos lejanos de igual duración y actividad similar. La hipótesis cambió en los 15 objetivos y en 12 controles. Sólo 6 palabras objetivo aparecían en la hipótesis. Ninguna de las 15 coincidía literalmente con la referencia de su toma. No había un acierto objetivo que se pudiera perder selectivamente. La invariancia de la neurona local ante una intervención fuera de su campo receptivo estaba impuesta por la arquitectura. No se observó una traducción correcta que cambiara sólo en el atributo intervenido.

## Diagnósticos posteriores a la apertura

Se mantienen separados de la prueba. Los cinco videos están expuestos desde ahora.

1. **Corrección del control facial.** La ablación inicial retiró los hombros necesarios para normalizar la cara y produjo curvas idénticas a la entrada nula en cinco de cinco videos. Se invalida esa interpretación facial. El control llamado manos también conserva los brazos. El módulo regions_v31 separa canales después de normalizarlos y reproduce los puntajes originales antes de intervenirlos. Cabeza y rostro solos dieron 9/40 ubicaciones y 0 primeros puestos, manos 14/40 y 4, y cuerpo con brazos 6/40 y 2. AUC de manos 0,500. La anulación de canales altera la representación y no reemplaza una variación natural.
2. **Vocabulario.** Faltaban 159 de 233 apariciones de contenido. Las 41 oraciones completas tenían alguna palabra inalcanzable. El piso de WER media literal era 36,77 % y el techo de F1 48,38 %. Se ejecutó el lector de subpalabras entrenado en V30, capaz de formar las 432 palabras. Obtuvo 134,12 % de WER media, 0,62 % de F1 y 0/31. Poder escribir el vocabulario no resolvió la traducción.
3. **Modalidad.** Se ajustó un lector auxiliar lineal regularizado de 14 señales de cabeza y rostro, usando sólo 486 fragmentos históricos y seis particiones sin grupos compartidos de 42 grupos de 45 emisiones. Se predicen marcas escritas de pregunta y la presencia literal de «no». Entre 35 grupos mixtos para «no», el AUC medio interno fue 0,658 frente a 0,599 de duración. En los 27 grupos mixtos de preguntas fue 0,601 frente a 0,764. Se emparejaron fragmentos de cada emisión por duración, sin reutilización por tarea y con razón máxima 1,10. Para «no» hubo 37/60 ordenamientos correctos frente a 33 con inversión y 28 con etiquetas mezcladas. Promediando las 26 emisiones, 56,1 % frente a 51,3 % y 46,7 %. Para preguntas hubo 20/37 en 18 emisiones, frente a 22 con inversión. Los pares igualan duración, no significado. En las cinco tomas externas no hubo positivos para «no». Las preguntas estaban en dos de cinco intervalos de una única toma. El AUC ahí fue 0,50 y con mezcla 0,67. El lector queda fuera de la generación.

## Verificación y decisión

Se reconstruyeron sin discrepancias 60 condiciones de traducción, 20 cruces, 70 condiciones locales y 30 salidas intervenidas con una implementación independiente. Pasaron 719 pruebas de código. Las métricas de texto se cotejaron de nuevo contra las huellas anteriores. El visor y el archivo con pesos, curvas y predicciones permanecen privados.

Próximo ensayo útil para el proyecto. Separar primero un conjunto con al menos dos narraciones independientes que compartan una proposición y sólo varíen un atributo verificable. Antes de gastar esa reserva, descartar en desarrollo cualquier lector que falle incluso con los conceptos correctos, que confunda duración con modalidad o que no localice mejor que las etiquetas reasignadas. Distinguir la detección de una negación del reconocimiento de qué predicado se niega. No abrir la prueba final de LSA-T ni pedir evaluación humana para compensar una reserva inadecuada.

Huella SHA-256 del informe cerrado y de la auditoría independiente, en ese orden.

```
10693b283457fda2fc4ad065bf9a62d765746925a7ed72a76d770954fdd7fff2
152f557d9a2ddcd15346fe98eeac5f0eb534f49d3fc07853a7bf14fd87afcdc0
```
