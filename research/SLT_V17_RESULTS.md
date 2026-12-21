# SLT-LSA V17 · Estabilidad visual y localización

**21 de diciembre de 2026.** El procesamiento nuevo conservó mejor el movimiento al volver a extraer el mismo video. El modelo distingue con cierta frecuencia cuál de dos tramos coincide con una negación del subtítulo. La búsqueda libre, la atribución de significado y la generación de español siguen sin evidencia suficiente para ofrecer subtítulos en vivo.

[Protocolo principal](SLT_V17_PROTOCOL.md) · [Búsqueda libre adicional](SLT_V17_LOCAL.md) · [Resultados de V16](SLT_V16_RESULTS.md) · [Interfaz de investigación](../tools/slt_lsa/README.md#slt-lsa-v17)

## Diseño

Se conservaron 453 tomas de LSA-T para ajuste y 134 tomas de siete emisiones distintas para desarrollo histórico. Cada toma completa había pasado los controles de continuidad y de una sola persona visible señando. No se verificó identidad común entre tomas. Se mantuvo cerrado TEST y no se solicitó evaluación humana. DEV ya se había examinado. Los intervalos son de subtítulos en español y pueden estar desplazados respecto de los movimientos o incluir más de una proposición.

Se mantuvieron cinco rotaciones por grupos. En cada una, tres pliegues ajustan el detector, otro calibra y otro se excluye de ambos procesos. Se promedian los cinco modelos de pliegue sobre DEV. Hay dos semillas por pliegue y cuatro variantes, con 36 épocas cada una. Los 40 ajustes se repitieron con parámetros y trayectorias de pérdida idénticos. La variante principal combina pérdida binaria de toma y preferencia local entre tramos de la misma toma, sólo para negación. Las preguntas se entrenan mediante la etiqueta global. Al inferir, las ventanas y sus puntajes se calculan sin consultar el subtítulo. Los márgenes de toma agregan los puntajes locales y restan el umbral de calibración. No se calibraron umbrales locales.

El ensayo de texto V17-T se entrenó por separado sobre TRAIN completo, con las dos semillas de V16-T, el mismo vocabulario de 512 fragmentos y 48 épocas. El segundo entrenamiento reprodujo los pesos. Sus cifras de ajuste no son resultados fuera de pliegue. La suite de herramientas pasó 450 pruebas, 27 nuevas en V17. Otro cálculo independiente reprodujo 1.628 valores del informe de marcas, búsqueda e intervenciones.

## Reloj y representación

Las poses archivadas se muestreaban redondeando hacia abajo. El lector anterior elegía el primer cuadro posterior o coincidente. Entre las 17.119 muestras de DEV, 16.605 diferían en un cuadro de origen. La discrepancia media de tiempo fue de 32,36 ms. La interfaz experimental V17 unifica el reloj de archivo para videos aprobados. El seguimiento nativo procesa todos los cuadros antes de seleccionar los que se conservan.

En los primeros 15 MP4 de TRAIN seleccionados de antemano, cambiar sólo el redondeo redujo la discrepancia geométrica de posición frente al archivo en 48,31 % y la de movimiento en 48,13 %. En las cinco tomas elegidas para seguimiento nativo, las reducciones frente a la ruta anterior fueron de 66,44 % y 67,00 %. En las 12 tomas de DEV con pares temporales, la corrección de reloj redujo las discrepancias en 44,29 % y 45,97 %. Las doce mejoraron en ambas medidas. La geometría archivada es una referencia de repetición, sin garantía de exactitud anatómica.

La representación parte de 72 variables geométricas de cabeza, cara y ambas manos. En ventanas de 24 muestras a 16 Hz se ajusta el peso del filtro a la cantidad observada, se conservan los huecos prolongados y se mide velocidad a tres muestras sin cruzar ausencias. Se resumen postura, dispersión, cambio absoluto y firmado, inversiones y desplazamiento entre extremos. El control inmediato conserva los canales, sin aplicar el filtro y con diferencias a una muestra. La intervención combina filtrado y horizonte de velocidad.

### Prueba principal de estabilidad

Para separar la estabilidad de una salida constante, se compara la distancia entre ventanas correspondientes del mismo video con la distancia cuando se desplaza la segunda secuencia media toma. Una razón menor indica mejor separación. La recuperación busca la ventana más cercana entre todas las del mismo video. Se normaliza en los grupos de ajuste y se pondera cada grupo por igual. Las cifras de esta prueba usan las dos extracciones originales de V16, sin corregir el reloj. Los cambios de reloj se midieron aparte.

| Panel | Representación | Razón de distancias | Recuperación exacta | Ventaja sobre media vuelta |
|---|---|---:|---:|---:|
| TRAIN, 30 tomas y 29 grupos | Histórica de V16-T | 0,4828 | 88,13 % | 97,13 % |
| TRAIN | Inmediata | 0,3788 | 89,02 % | 99,14 % |
| TRAIN | Estabilizada | 0,2915 | 94,29 % | 99,43 % |
| DEV, 134 tomas y 7 emisiones | Histórica de V16-T | 0,5130 | 92,25 % | 98,46 % |
| DEV | Inmediata | 0,3940 | 94,59 % | 98,95 % |
| DEV | Estabilizada | 0,3123 | 96,36 % | 99,42 % |

Se retuvo el panel completo. La razón mejoró en términos relativos en 23,04 % en TRAIN y 20,72 % en DEV respecto del control inmediato. La diferencia absoluta en DEV fue −0,0816 con intervalo del 95 % de −0,0864 a −0,0766. Se cumplió el criterio de estabilidad. El intervalo de la diferencia de recuperación exacta incluye cero. Todas las estimaciones de incertidumbre por remuestreo de grupos son descriptivas, en particular por las siete emisiones históricas de DEV.

## Distinguir dos tramos, buscar el movimiento y detectar la marca

Una comparación acertada exige que la media de las ventanas enteramente contenidas en el tramo marcado supere la del control de igual duración dentro de la toma. La búsqueda libre toma el primer máximo de la curva, sin recibir los intervalos. Acierta si su centro pertenece al fragmento de subtítulo marcado completo. El tercer resultado exige además detectar la marca en la toma con el umbral congelado.

| Negación | Mejor tramo entre dos | Centro del máximo en el fragmento | Detección y centro correctos |
|---|---:|---:|---:|
| TRAIN fuera del ajuste, V17 | 40/56 | 22/56 | 6/56 |
| TRAIN, sin estabilizar | 36/56 | 27/56 | 7/56 |
| TRAIN, sin pérdida de preferencia local | 32/56 | 26/56 | 5/56 |
| TRAIN, cuadros mezclados | 23/56 | 25/56 | 17/56 |
| DEV, poses de archivo | 8/11 | 8/11 | 6/11 |
| DEV, MP4 con reloj anterior | 10/11 | 8/11 | 5/11 |
| DEV, MP4 con reloj corregido | 8/11 | 8/11 | 4/11 |

En TRAIN, 40 de 56 equivalen al 71,43 % con intervalo del 95 % de 59,65 a 82,69 %. Se acertaron 24 de 32 si la marca iba primero y 16 de 24 si iba después. En 42 casos emparejados se acertaron 30 frente a 18 del control de posición en otra toma sin la marca. Se cumplió el criterio de preferencia débil. La diferencia con la versión inmediata tiene límite inferior cero y la diferencia con la versión sin pérdida local también admite valores negativos. No se ha aislado cuál de los componentes aporta la ventaja. La búsqueda libre de V17 en TRAIN obtuvo 39,29 % frente a una expectativa uniforme de 44,76 %. El control de cuadros mezclados incluso supera a V17 en detección y centro simultáneos.

El ensayo adicional V17-L entrenó cinco modelos para repartir probabilidad entre todas las ventanas. Subió la búsqueda libre de 22 a 32 de 56 en TRAIN y los aciertos conjuntos de 6 a 9. No superó de manera concluyente los controles de posición central y mezcla. En DEV la búsqueda cayó de 8 a 4 de 11 con ambas extracciones históricas. Se descarta su promoción.

Sólo se encontraron dos contrastes temporales de pregunta en TRAIN y uno en DEV, siempre con la pregunta al final. No permiten distinguir aprendizaje de un sesgo de posición. Sobre las 134 tomas históricas completas, V17 detectó 13 de 23 negaciones con 29 falsas alarmas de 111 en archivo. Con MP4 y reloj anterior fueron 9 de 23 con 28 falsas alarmas. Para preguntas fueron cero de nueve y una falsa alarma de 120 en las dos rutas, con cinco etiquetas desconocidas. Se mantiene la abstención. Las 12 tomas con reloj corregido son un subconjunto, no se extrapolan al resto.

## Qué mueve la decisión

Una réplica eligió el máximo y la otra midió la caída del margen al congelar la postura en ese tramo. Se usó otra ventana de igual duración, disjunta y de actividad próxima. Se preservaron los patrones de observación. Las pruebas separaron cara y cabeza, manos y conjunto. La caída adicional media sobre los 11 casos de DEV fue 0,561 para manos, 0,421 para cara y cabeza y 0,671 para todo el movimiento, en unidades de margen. Las regiones interactúan y sus valores no son aditivos.

En otra toma emparejada de la misma emisión sin la marca, congelar el máximo también afectó al detector. Al descontar ese efecto, la diferencia conjunta fue −0,454 en las 42 comparaciones de TRAIN, con intervalo de −0,916 a 0,009, y −0,330 en DEV, de −1,044 a 0,738. Esto impide interpretar la respuesta como evidencia específica de polaridad. Las perturbaciones también pueden introducir discontinuidades.

## Fidelidad del español

La distancia de edición entre hipótesis del mismo video bajó del 82,56 % al 67,55 % en promedio, con mejoras en las siete emisiones. Sólo una de 134 hipótesis quedó idéntica. La comparación entre tomas diferentes de la misma emisión dio 92,58 % en V17-T. La menor sensibilidad a la extracción coexistió con más errores frente a las referencias.

| Generador y ruta | WER | F1 de contenido | Frases exactas | Pares traducidos de negación y pregunta |
|---|---:|---:|---:|---:|
| V16-T archivo | 119,22 % | 0,19 % | 0/134 | 0/21 y 0/9 |
| V17-T archivo | 129,18 % | 0,41 % | 0/134 | 0/21 y 0/9 |
| V16-T MP4 anterior | 112,66 % | 0,36 % | 0/134 | 0/21 y 0/9 |
| V17-T MP4 anterior | 124,32 % | 0,34 % | 0/134 | 0/21 y 0/9 |

Las inserciones permiten que el error de palabras supere el 100 %. En un análisis posterior de intervención sobre el generador, sólo uno de nueve indicios de ajuste se repitió con ambas semillas. En DEV faltó una traducción inicial del enlace local en las doce tomas, por lo que no pudo probarse una pérdida específica del significado.

**Decisión.** Conservar la estabilización para investigación y el reloj común para comparar geometría. Mantener el diagnóstico experimental separado de una traducción de uso real. El paso pendiente requiere contrastes naturales que mantengan el predicado y cambien una única propiedad, con alcance e intervalo verificables y una grabación independiente reservada. No se habilitó salida pública ni validación humana.
