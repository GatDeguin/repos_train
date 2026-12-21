# SLT-LSA V13 · Negación, preguntas y seguimiento de dos personas

**21 de diciembre de 2026.** En una comparación de clips de la misma emisión, el detector asignó mayor puntaje al que tenía marca de negación en 497 de 745 pares. Con los cuadros mezclados acertó 425. La diferencia es de 9,66 puntos porcentuales, con intervalo del 95 % de 5,48 a 13,93. Esta es la evidencia más favorable del ciclo. Al clasificar cada clip por separado no se alcanzó el mínimo fijado frente a V11. Tampoco se demostró qué se niega o pregunta.

El sistema sigue en investigación. No hubo evaluación humana, traducción libre, activación pública ni prueba independiente. La decisión se tomó con el [protocolo previo](SLT_V13_PROTOCOL.md). El punto de comparación es [V12.1](SLT_V12_RESULTS.md).

## Qué representa un acierto

Cada clip obtiene dos puntajes visuales sin subtítulo, audio, información de la emisión, lista de opciones o acceso al otro clip. Se hacen dos lecturas sobre las mismas salidas.

- En la **ordenación de pares** se cuenta si el puntaje del clip con marca en el subtítulo es mayor. Cada empate vale medio acierto. Esta comparación presupone que uno de los clips tiene marca y el otro no.
- En la **decisión individual** el umbral se fija sin los clips evaluados. Para acertar un par hay que clasificar correctamente sus dos miembros. Se informan también los errores sobre todos los clips conocidos, incluidos los que no se pudieron emparejar. La exactitud balanceada promedia sensibilidad y especificidad.

El conjunto contiene 6.744 clips de TRAIN de LSA-T, 50 emisiones, 45 grupos de emisiones relacionadas y 5.763 clips sin coincidencia de subtítulo completo ni secuencias de cinco palabras con los otros pliegues. Las divisiones se heredaron de V12.1. Para cada pliegue se usaron otros tres para aprender y el restante para calibrar. V11 y V12-C habían usado cuatro para aprender. Se comparan sistemas completos, sin atribuir toda diferencia a la arquitectura.

Se identificaron 894 marcas negativas con las funciones automáticas congeladas de V11. Las preguntas se midieron con signos completos ordenados, para atender las omisiones detectadas en V12.1. Hay 609 positivas y 280 desconocidas, que se excluyen sólo en ese eje. Las comparaciones con las versiones previas usan estas mismas referencias. El español brinda supervisión débil y puede diferir de lo expresado en LSA. Estas cifras no son comparables directamente con el recuento de vínculos literales de V12.

## Resultados fuera del grupo usado para aprender

Los pares tienen intervalos disjuntos, misma emisión, longitud audiovisual en razón de hasta 1,25, misma condición del otro operador y ninguna coincidencia textual según el filtro anterior. No se repiten clips dentro de un eje. Hay 203 clips compartidos entre ejes. El tema, los participantes y las acciones pueden cambiar.

| Medida | Negación | Pregunta |
|---|---:|---:|
| Pares y grupos | 745 en 45 | 490 en 40 |
| Orden correcto | 497 · 66,71 % | 317 · 64,69 % |
| Intervalo del 95 % | 63,59 a 69,84 % | 61,03 a 69,05 % |
| Sólo duración y observación | 52,48 % | 47,45 % |
| Etiquetas permutadas dentro de emisión | 48,05 % | 47,14 % |
| Imagen estática | 55,44 % | 50,41 % |
| Cuadros mezclados | 57,05 % | 60,41 % |
| Secuencia invertida | 64,70 % | 61,22 % |
| Entrada vacía | 50,00 % | 50,00 % |
| Sin rasgos de cabeza del esqueleto | 64,30 % | 60,20 % |
| Sin rasgos de la malla facial | 58,93 % | 58,78 % |
| Sin rasgos de manos | 59,73 % | 60,41 % |

El remuestreo mantuvo completos los grupos representados en cada eje, con 5.000 réplicas y semilla 13000. Al quitar un grupo por vez, el mínimo de ordenación fue 65,87 % y 63,91 %. En preguntas, la ventaja de 4,29 puntos frente a la mezcla tiene intervalo de −0,73 a 9,56. Incumple tanto el margen de cinco puntos como el límite inferior positivo. En negación se cumplen los requisitos de ordenación. El desempeño al invertir el tiempo indica que todavía puede aprovecharse la apariencia o el movimiento sin su dirección original. Las supresiones regionales conservan las columnas de calidad y pueden producir entradas atípicas.

| Modelo | Pares con ambos correctos | Verdaderos positivos | Falsos positivos | Exactitud balanceada |
|---|---:|---:|---:|---:|
| V11 · negación | 235/745 | 468 | 1.866 | 60,23 % |
| V12-C · negación | 228/745 | 469 | 1.894 | 60,04 % |
| V13 · negación | 255/745 | 422 | 1.376 | 61,84 % |
| V11 · pregunta | 133/490 | 223 | 776 | 61,68 % |
| V12-C · pregunta | 139/490 | 234 | 856 | 61,90 % |
| V13 · pregunta | 108/490 | 200 | 764 | 59,90 % |

V13 evita 490 falsas negaciones y pierde 46 positivas frente a V11. El cambio de exactitud balanceada es de +1,62 puntos calculados antes del redondeo, por debajo de los dos requeridos. En preguntas evita 12 falsas marcas y pierde 23 positivas, con una variación de −1,79 puntos. La precisión de las marcas positivas de V13 es 23,47 % en negación y 20,75 % en preguntas. No se reajustaron los cortes a la vista de estos resultados.

## Qué información falta para demostrar comprensión

**Alcance.** Se buscaron cambios en cláusulas con el mismo lema de predicado, participantes y tema compatibles, con controles de repetición, tiempo, visibilidad y continuidad. Se seleccionaron cuatro pares de negación y diez de pregunta dentro de emisión. Ninguno aisló el cambio de sentido bajo el criterio estricto. Al cruzar las salidas ya congeladas con los 14 pares aproximados, V13 ordenó 4/4 y 6/10, con ambos miembros correctos en 2/4 y 0/10. Es un análisis posterior sin potencia para confirmar comprensión. Otros 26 clips contienen cambios entre cláusulas del mismo subtítulo. Se desconoce el tiempo exacto de cada cláusula.

**Localización.** La red recibe 116 medidas por muestra a 16 Hz y resume su media y dispersión en 132.449 bloques de hasta ocho muestras. Cada respuesta combina el bloque con sus vecinos. El puntaje global agrega los locales con una media exponencial en escala logarítmica. Las réplicas 1301 y 1302 se promedian antes de decidir. La primera elige el pico interior. La segunda puntúa al sustituir tres bloques por su media de entrenamiento y al intervenir otros tres disjuntos de actividad y visibilidad próximas. Se verificaron 10.807 comparaciones. Las curvas del visor son medias del conjunto de modelos, no la traza de selección.

Ocultar el pico también reduce el puntaje en clips sin la marca. Como comprobación exploratoria, se restó el efecto del intervalo de control y se comparó esa diferencia entre el miembro positivo y el negativo de cada par con ambas intervenciones válidas. Para 610 pares de negación resultó +0,031 unidades de puntaje, con intervalo de −0,050 a 0,117. En 267 de pregunta fue −0,037, con intervalo de −0,287 a 0,185. No se identificó con fiabilidad la ubicación de un operador.

## Regreso a los MP4 históricos

Se evaluaron las dos extracciones de los mismos 78 clips históricos. Se promediaron las diez redes entrenadas con etiquetas originales y los cortes de los cinco pliegues. El panel procede de tres emisiones y ya se conocía. Una emisión concentra 19 de los 21 pares negativos y 12 de los 16 interrogativos. La tabla incluye todos los pares con dos marcas conocidas y opuestas, sin aplicar la abstención de la interfaz.

| Lectura | Negación ordenada | Ambos correctos | Pregunta ordenada | Ambos correctos |
|---|---:|---:|---:|---:|
| Poses del proveedor | 12/21 | 7/21 | 7/16 | 2/16 |
| Recaptura MP4 | 13/21 | 5/21 | 6/16 | 3/16 |

En la misma recaptura, V11 acertó ambos miembros de 5 y 4 pares respectivamente, y V12-A de 1 y 7. Entre las dos rutas de V13 coincidieron 69 de 78 decisiones de negación y 75 de 78 de pregunta, incluyendo clips con referencia desconocida. Al exigir seguimiento de manos en ambos clips quedan seis pares negativos y diez interrogativos. En MP4 V13 resolvió uno de cada subconjunto.

## Un fallo de captura reproducible

En nueve videos de TRAIN seleccionados para inspección se contrastaron fotogramas, tiempos y posición de los hombros de la pista del proveedor. En tres, distintas personas movían las manos sucesivamente y el seguimiento único omitía parte de la otra persona. La lectura por dos mitades de altura completa generó dos pistas sincronizadas. En dos de las tres ventanas inspeccionadas se recuperó movimiento manual que el cuadro completo apenas registraba. En la tercera sólo se detectaron ambas manos en una de cuatro muestras del lado adicional. Las ventanas se eligieron por inspección, no permiten estimar la frecuencia del fallo.

La [interfaz de investigación](../tools/slt_lsa/README.md#slt-lsa-v13) ahora permite observar ambas pistas por separado en archivos con personas en posiciones fijas. No elige quién seña ni resuelve cruces, oclusiones o cambios de plano. Se comprobó en tres MP4 de dos personas y dos de cuadro completo. No se ensayó una cámara física.

## Decisión

Se conserva el hallazgo de ordenación de negación como resultado parcial. No se promueve el detector ni se generan frases. El siguiente paso es comprobar en material separado si se puede conservar la pista de la persona activa y reconocer cambios de operador con predicado y participantes estables. Se necesita evidencia independiente de correspondencia temporal para interpretar los picos y una traducción generada desde video para demostrar el hito final.
