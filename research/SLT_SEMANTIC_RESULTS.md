# SLT-LSA · Resultados de la ampliación y supervisión semántica

[Protocolo registrado antes de puntuar TEST](https://github.com/GatDeguin/repos_train/blob/ea9e6fbb1213ecbb6af937eb6dc0aaf5826b2f32/research/SLT_SEMANTIC_PROTOCOL.md) · [Ejecución](../tools/slt_lsa/README.md)

**La traducción libre de LSA continua sigue sin validar.** Al ampliar los datos, el F1 de palabras de la arquitectura con supervisión de español subió en las cinco grabaciones. Sin embargo, el control con videos intercambiados obtuvo un F1 mayor que la entrada correcta. La red sigue generando afirmaciones ajenas al mensaje, con errores especialmente graves en cifras y negaciones. Se mantienen desactivados los subtítulos por defecto.

## Qué se midió

La ampliación suma 1.536 secuencias de las mismas 50 grabaciones de entrenamiento. Son 2.474 clips, 2.316 textos normalizados distintos y unas 5,83 horas de secuencias. Se usaron 678 videos con puntos y 1.796 secuencias de puntos sin RGB. Las dos corridas ampliadas comparten el manifiesto de ajuste y el tokenizador, verificados por SHA-256. Cada adaptador tiene 1.116.037 parámetros. El codificador de español se ejecuta localmente durante el ajuste semántico y para el diagnóstico opcional.

Las 85 secuencias de desarrollo proceden de ocho grabaciones. La evaluación principal usa 100 clips con video de cinco grabaciones externas al ajuste. Se verificó que los nuevos clips de desarrollo y prueba no duplicaran los archivos de los paneles anteriores. Se habían estudiado otros segmentos de las mismas grabaciones TEST, por lo que los resultados no miden la transferencia a personas nuevas identificadas. No se recortaron ejemplos por rendimiento.

## Generación libre sobre los mismos 100 clips

| Modelo | F1 de palabras | F1 sin frecuentes | WER | Exactas | Negaciones omitidas de 14 | Cifras erradas de 13 |
|---|---:|---:|---:|---:|---:|---:|
| plus3 · 2.474 con guía semántica | 10,12 % | 2,07 % | 103,27 % | 0 | 13 | 13 |
| base3 · 2.474 sin esa guía | 10,29 % | 2,33 % | 103,20 % | 0 | 13 | 13 |
| initial3 · 938 con guía semántica | 8,99 % | 1,76 % | 108,62 % | 0 | 12 | 13 |
| Contraste anterior | 9,60 % | 1,51 % | 111,75 % | 0 | 12 | 13 |
| Solo puntos anterior | 8,77 % | 2,28 % | 110,15 % | 0 | 12 | 13 |

La mejora asociada a la ampliación fue de 1,14 puntos porcentuales en promedio, con cambios positivos en cinco de cinco grabaciones. En la comprobación bilateral con inversión de signos por grabación, dos de las 32 configuraciones fueron al menos tan extremas. La diferencia entre las dos versiones ampliadas fue de −0,17 puntos a favor del control sin guía, con 28 de 32 configuraciones al menos tan extremas. La variación entre semillas sigue pendiente. No se acreditó una ventaja adicional del codificador semántico.

El F1 es la media de la coincidencia de palabras por clip con multiplicidad. Se excluyeron 16 términos frecuentes en la columna de F1 filtrado. La WER es la distancia de edición total dividida por las palabras de referencia y admite valores superiores a 100 % por las inserciones. Se comparan palabras en minúsculas sin puntuación. La coincidencia exacta puede rechazar paráfrasis válidas. Las 100 referencias contienen varias palabras. Ninguna apareció completa en TRAIN. En 33 casos todas sus palabras se habían observado por separado. De 1.438 palabras de referencia, 1.249 estaban en el vocabulario observado. Las subpalabras permiten emitir otras formas. La falta de vocabulario por sí sola no explica el resultado.

## Qué parte de la evidencia procede de la imagen

| Entrada de plus3 | F1 | WER |
|---|---:|---:|
| Original | 10,12 % | 103,27 % |
| Otro clip de la misma grabación y duración contigua | 11,03 % | 106,68 % |
| Orden inverso | 10,65 % | 104,17 % |
| Cuadro fijo | 3,09 % | 99,93 % |
| Sin rama de video transferida | 11,51 % | 100,70 % |
| Sin geometría directa | 1,63 % | 98,82 % |
| Señal vacía | 0,00 % | 100,00 % |

Con las hipótesis libres de plus3, el F1 total favoreció el emparejamiento correcto en 16 de 50 pares. Favoreció el intercambio en 26 y empató en 8. El diagnóstico con los dos textos de referencia disponibles acertó 37 asignaciones. También acertó 37 con orden inverso y 28 con un cuadro fijo. Se comprobaron por separado los 50 márgenes del diagnóstico de referencia. El conteo con prefijos conocidos no se interpreta como precisión de traducción.

La comparación auxiliar entre la representación visual y los dos textos según el mismo codificador semántico acertó 37 pares con la entrada original, 30 con el orden inverso y 39 sin la rama de video. Al comparar con ese codificador los textos generados libremente hubo 30 aciertos, 19 errores y un empate. La dependencia del mismo modelo de texto que se usó para ajustar limita la interpretación de estas métricas.

## Control de calidad y decisión

Se recargaron las tres variantes nuevas y se reprodujeron las 300 hipótesis individuales. El agregador detectó que los lotes se guardaban por duración y la auditoría por orden de pares. Se corrigió la unión por identificador sin alterar los archivos de salida originales. El nuevo control rechaza identificadores duplicados, ausentes o incompatibles. Las comparaciones de pares ya usaban la clave explícita. Se verificaron los 3.500 textos vinculados al visor, incluidos los controles. Se probó la ruta de cámara sobre un MP4 histórico. No hubo prueba con webcam física ni revisión lingüística independiente de la muestra.

El obstáculo operativo es vincular el contenido generado a segmentos visuales concretos. Para el siguiente ensayo conviene contrastar cambios de cantidad, negación y referente en pares naturales revisados por personas competentes en LSA y de grabaciones independientes. No presentar el texto a terceros como interpretación fiable.
