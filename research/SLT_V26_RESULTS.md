# SLT-LSA V26 · El tamaño y el objeto en una narración continua

**Decisión del 22 de diciembre de 2026. Se mantiene desactivado el subtitulado.** Un lector de tamaño acertó las tres variantes de un mismo objeto. El intento de traducir el cambio completo falló en los 18 pares cuando cada pareja se evaluó con un único ajuste. Las cinco condiciones del [protocolo previo](SLT_V26_PROTOCOL.md) fallaron. No se solicitó validación humana.

## Alcance de la evaluación

Se revisaron otras 15 tomas de TRAIN de LSA-T sin incorporar ninguna al entrenamiento. Los dos títulos más próximos fallaron continuidad. Tras revisar solapamientos quedan 297 candidatas del inventario estricto. Todos sus grupos ya tuvieron algún tipo de exposición. DEV y TEST no intervinieron.

La nueva fuente fue [Ricitos de oro en LSA](https://www.educ.ar/recursos/154746/ricitos-de-oro-en-lsa), Ministerio de Educación de la Nación, Seguimos Educando, Educ.ar, CC BY-NC-SA. Se examinaron los 9.854 cuadros mediante seguimiento y se inspeccionaron muestras visuales. Se eligió una toma continua con una persona visible. El filtro automático no certifica identidad. De 64 intervalos disjuntos prefijados, 62 pasaron. La revisión de 3.824 cuadros de esos intervalos no encontró copias exactas entre segmentos. Se usaron nueve combinaciones de objeto y tamaño, 17 ejemplos de tamaño en personajes, diez repeticiones y 20 controles ajenos al contraste. Los otros seis intervalos quedaron sin función de evaluación. Los subtítulos ayudaron a establecer límites y referencias débiles. No hay alineación lingüística exacta.

Se excluyeron del detector la página ilustrada y la franja de subtítulos. Sólo ingresaron puntos y visibilidad. Se reinició el seguimiento por segmento para procesar 32 muestras directas o la secuencia a 30 Hz antes de remuestrearla a 32. Se exige acierto en ambas extracciones de cada escena. Ambas proceden de los mismos cuadros. Ni la segunda extracción ni los pliegues constituyen grabaciones independientes. El tamaño aparece siempre en el mismo orden y cada objeto va asociado a una única acción. Aunque el programa no recibe la posición narrativa, el ritmo, la postura y las pérdidas del seguimiento pueden ser informativos.

## Resultados en nueve combinaciones

Se omitieron tres combinaciones en cada uno de tres ajustes. Cada ajuste vio seis ejemplos con oración. Se generó texto palabra por palabra desde el final, con el supuesto previo de que el tamaño cierra la paráfrasis. Se añadió supervisión de tamaño de personajes sólo para esa última posición. La alternativa restringida aprendió tres comienzos y tres finales. La referencia son nueve paráfrasis breves con 57 palabras en total. Las dos últimas columnas cuentan ediciones en cada extracción. No deben sumarse.

| Sistema | Tamaño /9 | Objeto /9 | Ambos /9 | Acción /9 | Frase exacta /9 | Ediciones directa /57 | Ediciones nativa /57 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V25 congelado | 0 | 0 | 0 | 0 | 0 | 62 | 69 |
| Generador V23 reajustado | 2 | 4 | 0 | 4 | 0 | 23 | 19 |
| V26 con seis oraciones | 4 | 5 | 1 | 3 | 1 | 21 | 22 |
| **V26 con apoyo de personajes** | **6** | **5** | **3** | **3** | **2** | **20** | **20** |
| Composición restringida | 6 | 5 | 3 | 5 | 3 | 14 | 14 |
| Sólo máscaras de observación | 4 | 5 | 2 | 5 | 2 | 11 | 13 |
| Posturas sin orden | 5 | 6 | 2 | 6 | 2 | 13 | 13 |
| Sólo duración | 2 | 4 | 0 | 3 | 0 | 26 | 26 |
| Secuencia mezclada | 5 | 4 | 2 | 2 | 1 | 21 | 23 |
| Señal nula | 3 | 3 | 2 | 1 | 1 | 27 | 27 |

V25 es el único sistema aquí sin ajuste en esta narración. La diferencia con V26 incluye adaptación al dominio y estructura lingüística. La comparación entre las dos filas V26 aísla el apoyo adicional. El modelo de dos fragmentos repara una acción manteniendo iguales los aciertos de tamaño y objeto. El sistema que observa sólo detecciones iguala las frases exactas del primario y comete menos ediciones. No hay evidencia de superioridad del movimiento sobre estos controles.

## ¿Qué se conserva con un único ajuste?

Los dos aciertos completos del modelo primario corresponden a un contraste de tamaño. El cuadrado latino usó pesos distintos para cada escena. Se fijó una [prueba posterior](SLT_V26_PAIR_CHECK.md) que retira juntas las dos escenas de cada par y entrena con las siete restantes más los mismos apoyos. Queda sólo un ejemplo de la clase que comparten. El protocolo cambia también el soporte por clase. Las 18 parejas reutilizan las mismas nueve escenas.

| Contraste | Dos etiquetas del eje correctas | Tamaño y objeto en ambas | Dos frases enteras |
|---|---:|---:|---:|
| Mismo objeto, cambia tamaño | 4/9 | 0/9 | 0/9 |
| Mismo tamaño, cambian objeto y acción | 2/9 | 0/9 | 0/9 |

Ambos generadores obtuvieron esos mismos conteos. El lector auxiliar entrenado exclusivamente con 17 ejemplos de personajes logró 6/9 tamaños sin entrenar con los nueve objetos. Los aciertos se distribuyeron 2, 3 y 1 por objeto. La duración, la postura central, las posturas sin orden y la mezcla dieron 4/9 cada una. Las máscaras, la señal nula y la inversión dieron 3/9. De 216 permutaciones de etiquetas dentro de las tres series, ocho igualaron o superaron seis. Hay una única narración con orden constante, por lo que esta cuenta descriptiva no es una prueba de generalización.

En diez apariciones de cuatro mensajes repetidos se dejó una aparición afuera por vez. Los rasgos de movimiento acertaron 4/10 y conservaron la etiqueta correcta en ambos miembros de 2/8 pares equivalentes. Las máscaras obtuvieron 5/10 y 4/8. La equivalencia procede del texto. No se demostró invariancia ante cambios expresivos.

## Qué descartaron las intervenciones

En una sola fila se encontró una ventana de ocho muestras en la que ocultar las muñecas cambió el tamaño y preservó el resto de la paráfrasis en las dos extracciones. El borrado de dedos aislados no produjo ese efecto. La actividad de muñecas del mejor control disjunto fue 0,106 frente a 0,209 en la ventana elegida. Congelar, invertir o mezclar localmente preservó la decisión. La sensibilidad a la desaparición de una pista no identifica una trayectoria portadora de significado. La ventana se eligió por su efecto en la primera extracción. El lector auxiliar también conservó sus 6/9 con esos tres cambios locales.

El generador emitió una combinación ajena al contenido en los 20 controles de cada pliegue y extracción. Se examinó después si bastaría con subir la exigencia sobre los puntajes de comienzo y tamaño. Se tomaron el máximo y la diferencia entre los dos primeros de cada lector en ambas rutas. Para cada una de las dos frases correctas hay dos controles del mismo pliegue que la igualan o superan en las ocho coordenadas a la vez. Los conjuntos de controles son disjuntos. **Conservar los dos aciertos obliga a admitir por lo menos cuatro controles distintos** con cualquier filtro que sólo use esas coordenadas y siga aceptando al subir todas ellas. El argumento incluye umbrales sobre esos máximos y márgenes. No excluye un detector que aporte información nueva. Los puntajes de regresión carecen de calibración probabilística. No se ajustó ningún umbral en esta grabación.

## Verificación y decisión siguiente

Se fijaron las predicciones antes de calificarlas. Un recuento separado verificó 666 cadenas de 37 variantes. La repetición desde las poses con una carpeta de salida nueva reprodujo los pesos y las predicciones byte por byte. La entrega privada conserva datos derivados, evaluador, pruebas y comandos. La rama sólo incluye código e informes agregados.

~~~bash
source env25.sh
python -B check26.py
bash runs26/private.sh
~~~

El umbral previo era seis frases, tres pares por eje, dos frases de ventaja sobre controles, efecto selectivo en dos filas y cero invenciones en negativos. Se obtuvieron dos frases, un par de tamaño entre ajustes y ninguno de objeto, ninguna ventaja, una fila sensible y 20 invenciones. No se aprendió a delimitar oraciones en un flujo sin cortes ni se midieron negación y preguntas en esta ronda.

Cerrar esta grabación al ajuste. La prueba siguiente necesita un detector de pertinencia entrenado con ejemplos de otros contextos y una grabación reservada con orden de tamaños variable. Exigir pares con idénticos pesos, repeticiones, conservación del resto del mensaje y controles de actividad equiparables. No usar como evidencia nueva el material que motivó ese cambio.
