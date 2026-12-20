# Evaluación de SLT-LSA con transferencia multimodal

19 de diciembre de 2026 · [Protocolo](SLT_MULTIMODAL_PROTOCOL.md) · [Ejecución e instalación](../tools/slt_lsa/README.md)

**Decisión. Mantener como experimento.** En 86 clips de cinco grabaciones ajenas al ajuste, solo coincidieron dos despedidas de una palabra y una ocurrencia de «comencemos». Ninguna de las 81 referencias de varias palabras coincidió por completo. Los errores incluyeron sustituciones de nombres, omisiones de negación y contenido inventado. Las métricas automáticas admiten falsos negativos ante paráfrasis. No se certificó lingüísticamente la prueba ni se demostró comprensión de LSA continua.

## Ejecución reproducible

Se verificó el archivo de anotaciones contra el catálogo. Se recuperaron y verificaron los cuatro archivos históricos de T73D con las 352 poses originales de ajuste. Se sumaron pares de pose y video de GloSL en la revisión fijada. Se emplearon 938 clips TRAIN de 50 grabaciones, 121 DEV de ocho y 86 TEST de cinco. En los tres grupos se verificaron 1.145 hashes de pose y 805 de video distintos. La igualdad de archivos queda descartada. Pueden repetirse personas, contextos, cortes similares y escenas en distintas fuentes. Las 63 grabaciones corresponden a identificadores del catálogo, sin equivalencia garantizada con personas.

Se entrenaron tres adaptadores independientes durante 24 épocas con la semilla 191226. Se reutilizaron los pesos congelados de los dos codificadores DINOv2 y del codificador temporal de SHuBERT. Se ajustaron 902.368 parámetros en la fusión con generación de subpalabras en español y predicción auxiliar de palabras. En 598 ejemplos de entrenamiento había video y pose y en 340 solo pose. Un piloto previo de dos épocas emitió el mismo texto en los 583 ejemplos de ajuste que estaban disponibles. El ajuste principal se reinició desde cero. Se congelaron los adaptadores y se registraron las hipótesis antes del cotejo. La recarga del modelo reprodujo las 86 hipótesis de prueba.

| Conjunto | Clips | Frases exactas | F1 medio de palabras | WER |
|---|---:|---:|---:|---:|
| Ajuste | 938 | 73 | 26,32 % | 102,25 % |
| Desarrollo | 121 | 6 | 21,50 % | 104,99 % |
| Prueba | 86 | 3 | 18,99 % | 110,73 % |
| Agua desde MP4 | 10 | 0 | 18,27 % | 125,76 % |

Agua reutiliza tres videos del panel TEST. Se verificaron sus hashes y se evaluó la ruta de MediaPipe local por separado. Una prueba de flujo sobre un MP4 real produjo cuatro ventanas sin cortes lingüísticos provistos. No hubo prueba con cámara física. El reloj de cámara, las condiciones de iluminación y la latencia de una conversación en vivo siguen sin validarse.

## Qué aportó la señal visual

| Entrada en prueba | Exactas de 86 | F1 de palabras | WER | Pares con ambos marcadores de 20 |
|---|---:|---:|---:|---:|
| Fusión | 3 | 18,99 % | 110,73 % | 5 |
| Geometría entrenada aparte | 2 | 13,62 % | 113,92 % | 0 |
| Máscaras y duración entrenadas aparte | 1 | 12,06 % | 138,89 % | 2 |
| Otro clip de duración próxima | 1 | 11,08 % | 112,01 % | 0 |
| Cuadro fijo | 1 | 12,29 % | 112,65 % | 0 |
| Orden inverso | 1 | 15,14 % | 116,58 % | 2 |
| Sin señal visual | 0 | 6,69 % | 110,41 % | 0 |
| Sin rama RGB y temporal transferida | 0 | 10,62 % | 108,71 % | 1 |
| Sin geometría directa | 0 | 8,24 % | 98,94 % | 0 |

La WER es la suma de sustituciones, omisiones e inserciones dividida por las palabras de referencia. Puede exceder 100 % por las inserciones. El F1 compara intersección y tamaño de las bolsas de palabras conservando repeticiones. La coincidencia exacta se calcula sobre palabras en minúscula sin puntuación. La fusión mejora el F1 frente a los controles. La WER no mejora de manera uniforme. Al quitar ciertas entradas se producen respuestas más breves y la WER puede bajar incluso cuando el F1 cae.

En las 38 expresiones recurrentes el F1 pasó de 13,0 % con intercambio a 29,9 % con el video original. En los otros 48 clips pasó de 9,6 % a 10,3 %. El promedio en las cinco grabaciones favoreció al video original frente al intercambio en cada una. La mejora se concentra en expresiones repetidas. De 86 hipótesis, 47 coincidieron con algún subtítulo completo de TRAIN al normalizar el texto. Las tres coincidencias exactas también estaban presentes en TRAIN.

En 11 clips había menos de 12,5 % de observaciones válidas de manos. Su F1 fue 8,95 %. En los 75 restantes fue 20,46 % con tres coincidencias exactas. Esta diferencia descriptiva no identifica una causa. La visibilidad también cambia con el contenido y la realización televisiva.

La prueba contenía ocho referencias con marcadores léxicos de negación y seis con cifras. Ninguna de las ocho mantuvo un marcador del conjunto y ninguna de las seis conservó la secuencia de cifras. Se añadieron marcadores en otros siete clips y cifras en otros cinco. Estos recuentos son alertas léxicas. No verifican el alcance de la negación ni números expresados en palabras.

## Agradecimiento y despedida

En el contraste fijado, la generación libre acertó la palabra objetivo en 10 de 15 fragmentos y la agregó fuera de lugar en otros 23 sin ninguno de los dos marcadores. Entre las combinaciones de una misma grabación, en TRAIN acertó los dos marcadores en 86 de 159 pares y las dos frases exactas en dos. En DEV acertó ambos marcadores en 0 de 9 pares. En TEST lo hizo en 5 de 20 y en ningún par coincidieron las dos frases completas. Hay tres grabaciones con ambos marcadores en TEST y los pares reutilizan clips.

Dos pruebas exploratorias posteriores profundizan el diagnóstico sin ajustar el traductor con TEST.

- Una regresión lineal regularizada para elegir entre las dos categorías, entrenada con 196 ejemplos de TRAIN, acertó 14 de 15 con geometría, 13 de 15 con las representaciones de SHuBERT y 11 de 15 con duración y patrones de visibilidad. La tarea ya presupone que solo hay dos opciones. No mide generación libre.
- Al normalizar cada clip a 64 pasos, la fusión mantuvo ambos marcadores en 4 de 20 pares. Al intercambiar los canales de brazos y manos sin cambiar el resto, cero pares invirtieron correctamente las dos salidas. Las mezclas pueden ser incoherentes. Este resultado no excluye que se usen las manos, pero impide atribuirles el cambio semántico buscado.

## Límite de uso y próxima decisión

El modelo genera texto aun con una entrada vacía. La interfaz de cámara oculta hipótesis por defecto. La barrera técnica de visibilidad no certifica confianza. Antes de otra evaluación confirmatoria conviene construir un banco de pares con una persona activa, distintas duraciones y verificación de referentes, cantidades y negación por usuarios competentes de LSA. Hace falta una nueva reserva para futuras afirmaciones de generalización. Esta muestra ya fue examinada.

El código se integra en una rama de investigación. Los pesos entrenados, identificadores privados, hipótesis y planilla de cotejo quedan fuera del repositorio público.
