# SLT-LSA V16 · ¿El orden del movimiento aporta significado?

**21 de diciembre de 2026 · Resultado de investigación.** V16 no superó los controles de orden temporal ni la regla de reemplazo de los detectores anteriores. V16-T pudo representar casi todas las palabras del panel, pero aumentó el error de traducción en las siete emisiones de desarrollo. Se conserva la abstención y se incorporan dos mejoras de evaluación. La primera detecta cambios literales de alcance o de acción que pasaban inadvertidos. La segunda cuantifica cuánto cambia la respuesta al procesar otra vez el mismo video.

[Diseño visual](SLT_V16_PROTOCOL.md) · [Diseño de generación](SLT_V16_TEXT_PROTOCOL.md) · [Referencia V15](SLT_V15_RESULTS.md) · [Interfaz y reproducción](../tools/slt_lsa/README.md#slt-lsa-v16)

## Qué se entrenó

Se reutilizaron las tomas de LSA-T admitidas en el ciclo anterior, con una sola persona visible señando a lo largo de cada toma, control de continuidad y revisión visual previa a la puntuación. No se estableció que la persona fuera la misma entre grabaciones. Se verificaron las trazas y los recibos de 453 tomas de TRAIN, de 47 emisiones en 44 grupos, y 134 de DEV, de otras siete emisiones. Suman 59.866 y 17.119 muestras a 16 Hz. DEV ya había sido examinado. No se abrió TEST ni se solicitó validación humana.

**V16** usa 72 variables geométricas de rostro, cabeza, muñecas y manos, con máscaras de observación. Combina tres capas temporales residuales que consultan cuadros anteriores y posteriores a distancias de 1, 3 y 5 muestras. Agrega evidencia local con el logaritmo de la media de exponenciales. Aprende en conjunto formas del subtítulo y marcas de pregunta y negación. La pérdida incluye preferencias por positivos de la misma emisión. El uso de cuadros futuros impide presentarlo como decodificador en vivo.

En cada una de cinco rotaciones, tres pliegues entrenan, uno calibra y otro evalúa. El vocabulario de cada rotación se construye sólo en su ajuste. Se entrenaron dos semillas por rotación durante 18 épocas para el modelo temporal, un modelo limitado al cuadro actual y otro con etiquetas permutadas por emisión. Los 30 ajustes se repitieron y coincidieron los parámetros. DEV usa los márgenes medios de los cinco pliegues con umbrales congelados. Los modelos no reciben texto, identidad, emisión ni el otro miembro del par al inferir.

**V16-T** es un ensayo separado. Conserva las entradas de V15-T, su codificador y su decodificador recurrentes. Cambia la representación del español a 512 fragmentos BPE entrenados en TRAIN. Esta intervención también modifica la longitud objetivo, la capa de salida y la inicialización. Se entrenaron dos réplicas de 48 épocas. V16-T no usa los márgenes de V16 para generar texto.

## Asociación visual y orden

La prueba primaria pregunta si una palabra del subtítulo obtiene más puntuación en su toma que en otra de la misma emisión, con duración similar y sin esa palabra. Se da medio acierto al empate y el mismo peso a cada grupo después de promediar los controles de cada aparición. Hubo 534 apariciones de 107 formas escritas en 273 tomas positivas, 38 grupos y 1.894 comparaciones. Una forma escrita no equivale necesariamente a una seña.

| Condición sobre TRAIN fuera del ajuste del pliegue | Ordenaciones correctas |
|---|---:|
| V16 | 60,44 % |
| Mismos pesos de V16 con cuadros mezclados | 60,58 % |
| Secuencia invertida | 58,73 % |
| Sin manos | 56,24 % |
| Sin información facial ni de cabeza | 55,30 % |
| Modelo limitado al cuadro actual | 54,82 % |
| Disponibilidad y duración | 52,87 % |
| Entrenamiento con etiquetas permutadas | 50,72 % |
| Señal nula | 50,00 % |
| Imagen fija | 49,10 % |
| V15, postura media | 59,53 % |
| V15, ventanas locales | 56,18 % |

V16 obtuvo 60,44 % con intervalo del 95 % de 55,69 a 65,49 %. La diferencia emparejada frente a la mezcla fue −0,14 puntos, con intervalo de −3,39 a 3,05. La regla exigía dos puntos de ventaja y un límite inferior positivo frente a todos los controles especificados. No hay evidencia suficiente para atribuir el resultado al orden del movimiento.

Al igualar además duración anotada, actividad y postura, quedaron 176 apariciones en 25 grupos. La diferencia frente a mezclar fue de 1,80 puntos, con intervalo de −4,14 a 7,99. Sin comparaciones con riesgo de compartir cuadros en los bordes quedaron 172 y la diferencia fue 1,04 puntos, de −4,60 a 7,18. Se hicieron 5.000 remuestreos emparejados por grupo. Los análisis adicionales son exploratorios.

En DEV se requirió vocabulario común a los cinco ajustes. De las 33 formas comunes, 29 fueron evaluables. Con 95 apariciones, 674 comparaciones y seis emisiones, el resultado fue 44,01 %. Al retirar los bordes en duda fue 47,63 %. Cambian las palabras y las emisiones respecto del ensayo principal.

## Marcas en videos históricos de desarrollo

La exactitud balanceada promedia sensibilidad y especificidad. Para un par correcto deben acertarse los dos miembros con los umbrales fijos. Las cinco tomas con etiqueta desconocida de pregunta se excluyen del cálculo de esa marca. Se fuerzan decisiones, con cobertura separada del control de calidad de la interfaz.

| Marca | Modelo | Positivos detectados | Falsas alarmas | Exactitud balanceada | Pares correctos |
|---|---|---:|---:|---:|---:|
| Negación | V14 | 14/23 | 39/111 | 62,87 % | 9/21 |
| Negación | V14-D | 12/23 | 36/111 | 59,87 % | 8/21 |
| Negación | V15 | 12/23 | 34/111 | 60,77 % | 8/21 |
| Negación | V16 | 4/23 | 32/111 | 44,28 % | 1/21 |
| Pregunta | V14 | 3/9 | 17/120 | 59,58 % | 2/9 |
| Pregunta | V14-D | 3/9 | 15/120 | 60,42 % | 2/9 |
| Pregunta | V15 | 0/9 | 10/120 | 45,83 % | 0/9 |
| Pregunta | V16 | 1/9 | 2/120 | 54,72 % | 1/9 |

Aunque V16 ordenó correctamente 8 de los 9 pares de pregunta, mezclar los cuadros también produjo 8 de 9. La mejora parcial frente a V15 en preguntas no supera V14-D. Se mantienen las referencias anteriores de investigación. Los 21 y 9 pares se encuentran por debajo del requisito de 100 pares y diez grupos para confirmar la ordenación.

## Generación de español

| Métrica | V15-T ajuste | V16-T ajuste | V15-T DEV | V16-T DEV |
|---|---:|---:|---:|---:|
| Referencias completamente representables | 453/453 | 453/453 | 6/134 | 132/134 |
| Frases exactas normalizadas | 300/453 | 43/453 | 0/134 | 0/134 |
| Error de palabras, WER | 4,78 % | 56,01 % | 105,36 % | 119,22 % |
| F1 de contenido | 97,98 % | 49,24 % | 1,30 % | 0,19 % |
| Pares de negación, criterio histórico | 88/94 | 34/94 | 0/21 | 0/21 |
| Pares de pregunta, criterio histórico | 47/49 | 27/49 | 0/9 | 0/9 |

La capacidad de escritura subió de 1.465 a 1.996 de las 1.998 palabras de referencia. Entre las 637 apariciones generadas fuera del diccionario anterior, ninguna recuperó en su propia toma una de las 533 ausentes de aquel diccionario. V16-T requirió 2.382 ediciones sobre 1.998 palabras. Las inserciones pueden llevar el error por encima del 100 %. La diferencia frente a V15-T fue de 13,86 puntos más de WER, con intervalo de 9,91 a 19,05. La F1 de contenido cayó 1,12 puntos, con intervalo de −2,52 a −0,52. Se remuestrearon las siete emisiones 5.000 veces. La evidencia es exploratoria y no justifica ampliar por sí solo el vocabulario.

## Validez de los contrastes

Ninguno de los dos paneles contenía un par literal de pregunta o negación que conservara todas las demás palabras en orden según el criterio definido. Los pares históricos permiten comparar detección, pero pueden cambiar también de tema. Se examinó un ejemplo adicional dentro de DEV que comparte tres palabras entre la zona interrogada y la negada. Cambian dos ejes y otras proposiciones. V16 dio márgenes negativos para ambas marcas en ambas tomas, también en orden inverso. El ejemplo ya está incluido en los totales.

Se introdujeron deliberadamente ocho alteraciones en referencias de pares históricos, entre ellas invertir la acción prohibida. La métrica antigua aceptó las ocho. La nueva comprobación literal conservó las ocho referencias intactas y rechazó las ocho alteradas, los ocho intercambios y las ocho salidas vacías. También permite comprobar una pregunta y una afirmación con las mismas palabras, que el criterio de preferencia por bigramas no podía distinguir. Se preservan las dos métricas. Esta prueba posterior al ajuste evalúa el evaluador. No mide comprensión ni admite libremente paráfrasis. El éxito literal exige coincidencia en ambos lados y una dirección reconocible del contraste.

## Integridad de la muestra

Se contrastaron las anotaciones temporales y se revisaron las 44 alertas de similitud visual. No se identificaron recortes repetidos en las 29 alertas entre pliegues o paneles. Dos casos inciertos permanecieron dentro de su mismo pliegue. Los intervalos anotados no se solapan. La duración de los archivos excede algunos intervalos en hasta 1,03 s. Una cota conservadora señaló 121 parejas posibles de TRAIN y 67 de DEV. El análisis de sensibilidad retira comparaciones que involucren esas parejas, sin afirmar que se hayan compartido cuadros.

Un segundo cálculo independiente contrastó 1.276 valores del detector y reconstruyó las métricas de generación. Al procesar las 587 secuencias archivadas una por una coincidieron los márgenes y las secuencias de fragmentos generados. La suite del proyecto completó 316 pruebas.

## Qué ocurre al empezar por los píxeles

Se volvieron a extraer las poses de los 134 MP4 originales de DEV, con huellas verificadas, el mismo número de muestras por toma y reinicio del rastreador en cada archivo. Dos procesos interrumpidos se reanudaron hasta completar las 134 tomas sin duplicación. Se congelaron los resultados antes de unirlos a las referencias. Los pesos y umbrales permanecieron fijos. El filtro de movimiento admitió las 134 extracciones. Es un análisis posterior sobre los mismos videos históricos.

| Indicador | Poses archivadas | Extracción local de MP4 |
|---|---:|---:|
| Negaciones detectadas | 4/23 | 4/23 |
| Falsas alarmas de negación | 32/111 | 28/111 |
| Preguntas detectadas | 1/9 | 1/9 |
| Falsas alarmas de pregunta | 2/120 | 2/120 |
| Pares de detección de negación y de pregunta | 1/21 y 1/9 | 1/21 y 1/9 |
| Frases exactas normalizadas | 0/134 | 0/134 |
| Pares estrictos de traducción de negación y de pregunta | 0/21 y 0/9 | 0/21 y 0/9 |
| F1 de contenido | 0,19 % | 0,36 % |
| Error de palabras | 119,22 % | 112,66 % |

En 124 tomas se conservaron ambas decisiones. Las diez diferencias afectaron a negación y dejaron siete aciertos nuevos y tres pérdidas. Todas las hipótesis de texto cambiaron. La distancia de edición entre las dos salidas, dividida por la longitud de la más larga y promediada con igual peso por emisión, fue de 82,56 %. Varió entre 77,14 y 88,64 % según la emisión. La misma distancia respecto de la salida con secuencia invertida fue 88,59 %, con secuencia mezclada 94,05 % y al sustituir una toma completa por otra de la misma emisión 94,27 %. Esta distancia mide inestabilidad. El error de palabras de la tabla compara cada hipótesis con el subtítulo correspondiente.

Dos comprobaciones posteriores acotan el problema. Al igualar el formato de las poses de archivo al de la ruta local, de 508 a 505 columnas, se reprodujeron exactamente los márgenes y símbolos de las 134 tomas. En las dos tomas temáticamente próximas se repitió también la extracción local desde los MP4 y se obtuvieron los mismos tensores, márgenes y símbolos locales. El tokenizador y los dos generadores se entrenaron una segunda vez con resultados idénticos. El cambio entre rutas indica sensibilidad a la representación visual que recibe la red. La causa precisa dentro de la extracción sigue abierta.

## Decisión y próximo ensayo

Se mantiene desactivada la traducción de cámara. La interfaz sólo emite datos experimentales para tomas admitidas. El siguiente ensayo debe medir la estabilidad entre extracciones en TRAIN y conservar la discriminación entre proposiciones distintas. Para probar comprensión hace falta primero un contraste natural de la misma proposición con una única diferencia verificable, y luego una grabación reservada distinta. Se necesita localizar el predicado, el alcance de la marca y sus argumentos antes de atribuir el cambio de texto al movimiento. Las dos ramas entrenadas aquí no superaron las condiciones para avanzar a validación humana.
