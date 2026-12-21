# V12-C · Precisión y estabilidad

Ensayo posterior a V12-A y a B en 1.440 clips. Se conoce la regresión de precisión en A. Estos pliegues son de investigación. Se fija un ensayo de corrección por acuerdo entre emisiones antes de calcularlo. No reutilizar los puntajes de verificación como supervisión, no habilitar el texto público ni usar estos datos como prueba inédita.

## Hipótesis y rivales

Forzar varias relaciones en casi todos los clips aumentó los falsos positivos. Una relación apoyada por ejemplos visualmente próximos de dos emisiones distintas podría merecer prioridad. El acuerdo también podría aparecer por duración y visibilidad o por la repetición de fórmulas de presentación. Se comparará con los mismos vecinos calculados sólo sobre duración y visibilidad y con la reasignación de textos dentro de cada emisión. Se examinarán los textos no repetidos por separado.

## Intervención congelada

Reajustar con las mismas cinco particiones de A. Usar las 865 columnas visuales de V11 estandarizadas sólo en el ajuste y similitud coseno. Buscar los 32 vecinos más cercanos fuera de la emisión evaluada. Para cada terna objetivo del inventario de A, sumar los apoyos por emisión distinta, sin contar dos veces un mismo clip o programa. Conservar como máximo una terna que tenga al menos dos emisiones de apoyo. Ordenar por cantidad de apoyos y desempatar por puntaje de A. Elegir el rol del núcleo como en A. Comenzar con los eventos que predice V11 para ese video. Si existe candidato, reservar las dos posiciones de la terna y llenar el resto según V11. Si no existe, emitir exactamente los eventos de V11. No se incrementa la longitud, no se limita ningún operador con reglas por palabra. Las condiciones de disponibilidad y permutación cambian sólo el apoyo de los vecinos, manteniendo la propuesta visual base y los puntajes de desempate de A.

Una alternativa aprendida, sin ajuste posterior. Presupuesto 5 minutos CPU por pliegue. Para conservarla como vía de investigación debe mejorar el F1 de relaciones en al menos 0,5 puntos sobre V11 con intervalo inferior positivo por emisión, mejorar también al quitar repeticiones y superar los dos controles. Debe igualar o mejorar la precisión de ternas de V11, conservar la precisión de palabras dentro de un punto y no aumentar los falsos roles negativos o interrogativos. El resultado no sustituye la decisión de A.

## Comprobación ampliada de B

Si se obtienen las 6.744 poses con SHA de archivo original verificado, repetir B en esa lectura completa. Cuando cambie el redondeo de la pose derivada frente a la archivada, medir la diferencia, guardar ambas huellas, no atribuir una causa sin evidencia y usar las características de la nueva lectura para todos los brazos de esta comprobación. No mezclar características entre lecturas. Exigir las mismas máscaras y un desvío máximo por columna inferior a 0,001 respecto de V11. En caso de diferencia mayor, detener la ampliación. B en 1.440 casos con igualdad exacta sigue siendo el ensayo registrado inicial. La ampliación usa las mismas tres semillas sin selección. Se permiten 30 minutos adicionales de ajuste en CPU y 8 GiB de memoria agregada.
