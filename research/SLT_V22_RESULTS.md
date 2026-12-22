# SLT-LSA V22 · Alinear el movimiento y comprobar qué llega al español

21 de diciembre de 2026 · [Protocolo](SLT_V22_PROTOCOL.md) · [Dirección](SLT_V22_DIRECTION.md) · [Ejecución](../tools/slt_lsa/README.md#slt-lsa-v22) · [V21](SLT_V21_RESULTS.md)

**Decisión.** Conservar la alineación elástica para comparar dos seguimientos de la misma toma. Rechazar los dos generadores de V22. La versión anterior conserva más contenido y tampoco es apta para subtitular. El bucle se detiene antes de reajustar sobre todo TRAIN o consultar DEV.

## Lectura del resultado

Una red puede saber exactamente dónde está una ventana de video y aun así perder lo que expresa la persona. Para distinguir estas capacidades evaluamos tres cuestiones por separado.

1. ¿Se recupera el mismo intervalo en dos extracciones visuales independientes en su procesamiento?
2. ¿El orden del movimiento aporta información sobre las palabras, la negación y las preguntas en otras grabaciones?
3. ¿Se genera una oración con el cambio de significado correcto sin acceso al texto de referencia?

Las 568 tomas de TRAIN provienen de 47 emisiones en 44 grupos. Cada toma había pasado el filtro de continuidad y de una sola persona visible señando. La identidad común entre grabaciones no está comprobada. Se conservan los cinco pliegues de V21. Son segmentos previamente delimitados, con subtítulos como supervisión débil. Los experimentos son internos y los pliegues se reutilizaron en investigación. No hubo validación humana, acceso a TEST ni evaluación en DEV en esta ronda.

## Dos lecturas, un mismo instante

Se compararon las poses archivadas a 16 Hz con el seguimiento sobre todos los cuadros del MP4 antes de muestrear. Hay 72 segundas lecturas previas y 50 adicionales elegidas por grupo y duración sin texto. Las 122 tomas cubren 44 grupos. Una advertencia de seguimiento de muñecas anula las diez consultas de esa toma. Cada intervalo de 24 muestras se busca a paso de una muestra entre todas las posiciones de la segunda lectura. En total hubo 2.370 consultas. En la tabla se promedia por toma, luego por grupo y finalmente entre grupos.

V22 aprende diez pesos no negativos sobre distancias de geometría, postura, trayectoria y desplazamiento mediante contraste de la ventana correspondiente con vecinas de la misma toma. El ajuste excluye el pliegue evaluado y los pares con alerta. V17 usa sus medidas estables con el mismo reloj y búsqueda densa. La comparación es de representaciones y no reproduce el anterior examen de DEV.

| Acierto de inicio exacto | Ritmo original | Adelanto interior | Primero demora y luego adelanto | Galería mezclada |
|---|---:|---:|---:|---:|
| V17 | 84,39 % | 48,10 % | 65,77 % | 2,87 % |
| V22 | 99,21 % | 7,50 % | 76,05 % | 2,46 % |
| V22-E elástica | 98,91 % | 98,67 % | 98,67 % | 2,49 % |
| Misma geometría de V22-E, recorrido rígido | 99,43 % | 8,02 % | 81,70 % | 2,66 % |
| Sólo dos extremos de V22-E | 98,15 % | 98,15 % | 98,15 % | 2,39 % |
| V22-E sin puntuar extremos | 98,52 % | 97,53 % | 97,08 % | 2,41 % |

En limpio V22 sumó 14,82 puntos a V17. El intervalo descriptivo del recuento independiente, con 20.000 remuestras pareadas de grupos, va de 11,44 a 18,62. Frente a los mismos bloques con pesos iguales la diferencia fue de 1,25 puntos [0,35 a 2,61]. En las 50 lecturas adicionales se obtuvieron 99,83 % y 82,67 % para V22 y V17. En el total, postura sin orden alcanzó 83,57 %, máscaras 42,90 % y energía 98,54 %. La diferencia frente a energía fue frágil, con 33 empates en 44 grupos y p bilateral de intercambio de 0,073. El bloque de brazos y cabeza por sí solo produjo 99,08 %. No se demostró una ventaja clara de la fusión frente a ese bloque.

La consulta alterada por un adelanto sinusoidal de hasta dos muestras desplazó sistemáticamente los resultados de V22. En las 2.118 ventanas interiores sin alerta sólo hubo cinco aciertos exactos. A partir de ese fallo se fijó un segundo ensayo exploratorio sobre las mismas tomas. V22-E aprende escalas y costes entre lecturas y permite avances locales de cero, una o dos muestras dentro de una banda de cuatro. Se añadió una segunda alteración triangular. Ambas conservan los extremos y utilizan índices repetidos u omitidos. Frente al recorrido rígido con las mismas distancias, el recorrido elástico ganó 90,65 y 16,97 puntos respectivamente, con un coste de 0,53 en limpio. Los dos 98,67 % corresponden a las mismas 2.345 consultas acertadas. Un segundo cálculo reprodujo las 4.740 decisiones.

**Límite importante.** El control de dos extremos casi agota esta tarea. La repetición y las perturbaciones sintéticas no equivalen a una nueva realización natural de la seña. La prueba acredita sincronización entre dos lecturas y deja abierta la identificación de la parte del movimiento que modifica el sentido.

## De la señal al contenido

En un panel exploratorio elegido por subtítulos y congelado antes de medir V22 se separaron 24 contrastes y cuatro controles de conservación de contenido. Dos controles son fórmulas idénticas y dos admiten una equivalencia aproximada. No se demostró que sólo varíe la expresión. Para ordenar pares por similitud se recalibraron los pesos en las 220 tomas de los 24 grupos ajenos al panel. La distancia global ubicó a los controles por delante de los contrastes en 29 de 96 comparaciones con V22, 75 con V17 y 57 con duración. Son cuatro controles reutilizados, no 96 observaciones independientes. No se invirtió la distancia para aprovechar el resultado.

Para 128 palabras recurrentes, la regresión léxica dentro de cada emisión dio AUC macro de 0,577 en V22 y 0,594 en V17. Con duraciones parecidas, V22 dio 0,554, V17 0,589 y cuadros mezclados 0,564. Al retirar cualquier grupo se sostuvo la desventaja frente a V17.

Tras la falla del traductor se probó otra hipótesis mediante una regresión de diferencias entre tomas de la misma emisión. Sólo se exige ordenar dos puntajes individuales según la marca del subtítulo. En negación se acertaron 51/94 pares con orden real y 51/94 con mezcla. En preguntas fueron 23/49 y 20/49. Por grupos, la preferencia real fue de 58,08 % y 48,55 % respectivamente. En ambos ejes el intervalo de la diferencia con el azar incluye cero. No se alcanzó el criterio para localizar movimientos con este detector.

## Traducción libre desde poses

Se entrenaron dos generadores por pliegue, doce épocas, semilla 2203, con atención temporal sobre la misma proyección visual de 160 dimensiones. Los vocabularios y máximos de longitud se calcularon por ajuste. Las ramas usan palabras o subpalabras BPE con respaldo de bytes. El presupuesto de épocas y dimensión oculta coincide. Cambian tamaño de salida, cantidad de pasos y coste. V22-E quedó fuera de estos generadores porque compara dos lecturas. En inferencia el traductor recibe una sola. La salida se verificó con orden de lotes invertido y se selló antes de puntuar.

| Sistema | Frases que puede escribir de 568 | Exactas nuevas | Exactas repetidas | F1 contenido nuevas | WER nuevas | Pliegues aptos |
|---|---:|---:|---:|---:|---:|---:|
| V21 | 62 | 0/560 | 2/8 | 3,02 % | 118,19 % | 0/5 |
| V22 palabras | 62 | 0/560 | 0/8 | 1,33 % | 100,38 % | 0/5 |
| V22 subpalabras | 566 | 0/560 | 0/8 | 1,10 % | 103,06 % | 0/5 |

«Nuevas» indica que el texto normalizado no apareció en los otros cuatro pliegues. La F1 compara contenido léxico y la WER mide ediciones por palabra de referencia, incluidas inserciones. Hubo una salida sin palabras en V22 por palabras y dos en subpalabras. Entre las 558 nuevas con respuesta de los tres modelos, V21 recuperó 91 coincidencias de contenido, V22 por palabras 28 y por subpalabras 32. La primera variante de V22 produjo 1.458 inserciones menos y 1.871 omisiones más que V21. La caída de F1 subsiste al excluir cualquier grupo. La mejora numérica de WER oculta pérdida de contenido.

- En las dos variantes, la F1 con cuadros mezclados superó la real, 1,62 % y 1,21 %. La duración sola de V21 dio 1,35 %. Con señal nula los dos generadores siguieron produciendo palabras en todas las tomas.
- Ambos fallaron en los 94 pares negativos, los 49 interrogativos y los 24 contrastes. En los cuatro controles de equivalencia V21 conservó uno y V22 ninguno. Los paneles se solapan. Una pareja estricta exige conservar el contenido pertinente además de la dirección de la marca.
- En 568 tomas, ambas ramas introdujeron negación en 33 tomas sin ella. Los vínculos correctos entre marca negativa y palabra siguiente fueron 0/154 y 1/154. Los bigramas de preguntas recuperados fueron 0/352 y 1/352. Ninguna recuperó una cantidad junto a su vecino correcto en las 161 oportunidades.
- Sólo tras sellar y puntuar las frases libres se entregó al generador un resumen sin orden de los tokens correctos disponibles. Así se obtuvieron 10/94 y 7/49 en la rama de palabras y 5/94 y 2/49 en la de subpalabras. Ambas siguieron en 0/24 contrastes. Esta asistencia revela parte de la respuesta y no mide traducción visual.

## Decisión del ciclo

El segundo entrenamiento desde cero reprodujo 63 archivos byte a byte, incluidos los diez modelos y sus predicciones. El bucle registra la parada y solicita mejores ejemplos emparejados. Los controles de sincronización justifican conservar V22-E para diagnóstico. El primer problema lingüístico pendiente es transferir una relación visual a otra grabación. El generador también pierde relaciones aun con ayuda léxica. Hace falta verificar el soporte de contrastes naturales con distinto ritmo y límites, conservar el contexto y reservar emisiones completas antes de otro ajuste. La cámara y la aplicación no cambian.

## Búsqueda posterior al rechazo

Se buscaron ejemplos adicionales en el catálogo de TRAIN. Ninguno de los 24 contrastes alcanzó el contexto y el foco requeridos en tres grabaciones de apoyo por lado. Se preseleccionaron por texto 17 pares alternativos en 11 emisiones y una toma con las dos formas en el mismo subtítulo. Se revisaron 9.774 cuadros en 35 tomas, con 32 lecturas nuevas y tres controles anteriores. Sólo dos tomas pasaron el filtro automático de continuidad y de una persona visible. Pertenecían a pares diferentes. Ninguno de los 17 pares pasó por ambos lados y también falló la toma aislada. Los detectores pueden confundir imágenes insertadas con otras personas. Se mantuvo la exclusión de los casos dudosos. Ninguna de estas tomas se incorporó al ajuste ni a la evaluación. La búsqueda se limita a esta preselección.
