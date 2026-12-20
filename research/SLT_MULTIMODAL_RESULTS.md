# Evaluación de SLT-LSA con transferencia multimodal

19 de diciembre de 2026 · [Protocolo](SLT_MULTIMODAL_PROTOCOL.md) · [Ejecución e instalación](../tools/slt_lsa/README.md)

**Decisión. Mantener como experimento.** En 86 clips de cinco grabaciones ajenas al ajuste, solo coincidieron dos despedidas de una palabra, ambas «chau». Ninguna de las 81 referencias de varias palabras coincidió por completo. Los errores incluyeron sustituciones de nombres, omisiones de negación y contenido inventado. Las métricas automáticas admiten falsos negativos ante paráfrasis. No se certificó lingüísticamente la prueba ni se demostró comprensión de LSA continua.

## Ejecución reproducible

Se verificó el archivo de anotaciones contra el catálogo. Se recuperaron y verificaron los cuatro archivos históricos de T73D con las 352 poses originales de ajuste. Se sumaron pares de pose y video de GloSL en la revisión fijada. Se emplearon 938 clips TRAIN de 50 grabaciones, 121 DEV de ocho y 86 TEST de cinco. En los tres grupos se verificaron 1.145 hashes de pose y 805 de video distintos. La igualdad de archivos queda descartada. Pueden repetirse personas, contextos, cortes similares y escenas en distintas fuentes. Las 63 grabaciones corresponden a identificadores del catálogo, sin equivalencia garantizada con personas.

Se entrenaron tres adaptadores independientes durante 24 épocas con la semilla 191226. Se reutilizaron los pesos congelados de los dos codificadores DINOv2 y del codificador temporal de SHuBERT. Se ajustaron 902.368 parámetros en la fusión con generación de subpalabras en español y predicción auxiliar de palabras. En 598 ejemplos de entrenamiento había video y pose y en 340 solo pose. Un piloto previo de dos épocas emitió el mismo texto en los 583 ejemplos de ajuste que estaban disponibles. El ajuste principal se reinició desde cero. Se congelaron los adaptadores y se registraron las hipótesis antes del cotejo. La recarga del modelo reprodujo las 86 hipótesis de prueba.

| Conjunto | Clips | Frases exactas | F1 medio de palabras | WER |
|---|---:|---:|---:|---:|
| Ajuste | 938 | 73 | 26,43 % | 102,70 % |
| Desarrollo | 121 | 6 | 21,59 % | 104,81 % |
| Prueba | 86 | 2 | 17,83 % | 110,63 % |
| Agua desde MP4 | 10 | 0 | 18,27 % | 125,76 % |

Agua reutiliza tres videos del panel TEST. Se verificaron sus hashes y se evaluó la ruta de MediaPipe local por separado. Una prueba de flujo sobre un MP4 real produjo cuatro ventanas sin cortes lingüísticos provistos. No hubo prueba con cámara física. El reloj de cámara, las condiciones de iluminación y la latencia de una conversación en vivo siguen sin validarse.

## Corrección de evaluación

La primera evaluación dio tres coincidencias exactas sobre 86. Al reordenar los lotes, la salida de un control cambió. La primera convolución podía introducir valores en las posiciones de relleno y la segunda leerlos. Se añadió una máscara entre ambas y se recalcularon las métricas sin actualizar los pesos. Se perdió una coincidencia de una palabra. Las cifras de este informe corresponden a la evaluación corregida. Los tres adaptadores dieron ahora los mismos textos en los 86 clips por separado y en dos órdenes de lote. Los pesos proceden de la corrida original. Un nuevo entrenamiento con el código corregido puede cambiar los valores.

## Qué aportó la señal visual

| Entrada en prueba | Exactas de 86 | F1 de palabras | WER | Pares con ambos marcadores de 20 |
|---|---:|---:|---:|---:|
| Fusión | 2 | 17,83 % | 110,63 % | 5 |
| Geometría entrenada aparte | 2 | 13,50 % | 113,92 % | 0 |
| Máscaras y duración entrenadas aparte | 0 | 10,81 % | 139,11 % | 0 |
| Otro clip de duración próxima | 1 | 11,06 % | 112,65 % | 0 |
| Cuadro fijo | 1 | 12,21 % | 112,75 % | 0 |
| Orden inverso | 1 | 14,99 % | 118,92 % | 2 |
| Sin señal visual | 0 | 6,64 % | 107,86 % | 0 |
| Sin rama RGB y temporal transferida | 0 | 10,75 % | 107,76 % | 1 |
| Sin geometría directa | 0 | 8,22 % | 99,04 % | 0 |

La WER es la suma de sustituciones, omisiones e inserciones dividida por las palabras de referencia. Puede exceder 100 % por las inserciones. El F1 compara intersección y tamaño de las bolsas de palabras conservando repeticiones. La coincidencia exacta se calcula sobre palabras en minúscula sin puntuación. La fusión mejora el F1 frente a los controles. La WER no mejora de manera uniforme. Al quitar ciertas entradas se producen respuestas más breves y la WER puede bajar incluso cuando el F1 cae.

En las 38 expresiones recurrentes el F1 pasó de 13,0 % con intercambio a 27,4 % con el video original. En los otros 48 clips pasó de 9,5 % a 10,3 %. El promedio en las cinco grabaciones favoreció al video original frente al intercambio en cada una. La mejora se concentra en expresiones repetidas. De 86 hipótesis, 46 coincidieron con algún subtítulo completo de TRAIN al normalizar el texto. Las dos coincidencias exactas también estaban presentes en TRAIN.

En 11 clips había menos de 12,5 % de observaciones válidas de manos. Su F1 fue 8,95 %. En los 75 restantes fue 19,13 % con dos coincidencias exactas. Esta diferencia descriptiva no identifica una causa. La visibilidad también cambia con el contenido y la realización televisiva.

La prueba contenía ocho referencias con marcadores léxicos de negación y seis con cifras. Ninguna de las ocho mantuvo un marcador del conjunto y ninguna de las seis conservó la secuencia de cifras. Se añadieron marcadores en otros siete clips y cifras en otros cinco. Estos recuentos son alertas léxicas. No verifican el alcance de la negación ni números expresados en palabras.

## Agradecimiento y despedida

En el contraste fijado, la generación libre acertó la palabra objetivo en 10 de 15 fragmentos y la agregó fuera de lugar en otros 24 sin ninguno de los dos marcadores. Entre las combinaciones de una misma grabación, en TRAIN acertó los dos marcadores en 87 de 159 pares y las dos frases exactas en dos. En DEV acertó ambos marcadores en 0 de 9 pares. En TEST lo hizo en 5 de 20 y en ningún par coincidieron las dos frases completas. Hay tres grabaciones con ambos marcadores en TEST y los pares reutilizan clips.

Dos pruebas exploratorias posteriores profundizan el diagnóstico sin ajustar el traductor con TEST.

- Una regresión lineal regularizada para elegir entre las dos categorías, entrenada con 196 ejemplos de TRAIN, acertó 14 de 15 con geometría, 13 de 15 con las representaciones de SHuBERT y 11 de 15 con duración y patrones de visibilidad. La tarea ya presupone que solo hay dos opciones. No mide generación libre.
- Al normalizar cada clip a 64 pasos, la fusión mantuvo ambos marcadores en 4 de 20 pares. Al intercambiar los canales de brazos y manos sin cambiar el resto, cero pares invirtieron correctamente las dos salidas. Las mezclas pueden ser incoherentes. Este resultado no excluye que se usen las manos, pero impide atribuirles el cambio semántico buscado.

## Límite de uso y próxima decisión

El modelo genera texto aun con una entrada vacía. La interfaz de cámara oculta hipótesis por defecto. La barrera técnica de visibilidad no certifica confianza. Antes de otra evaluación confirmatoria conviene construir un banco de pares con una persona activa, distintas duraciones y verificación de referentes, cantidades y negación por usuarios competentes de LSA. Hace falta una nueva reserva para futuras afirmaciones de generalización. Esta muestra ya fue examinada.

El código se integra en una rama de investigación. Los pesos entrenados, identificadores privados, hipótesis y planilla de cotejo quedan fuera del repositorio público.
