# SLT-LSA V28 · Detección de lugares en una narración

22 de diciembre de 2026 · Investigación con una sola persona visible por toma. Referencias automáticas a partir de subtítulos publicados. Sin validación humana.

## Decisión

Se conserva el filtro de bienvenidas para investigación. Se agrega un buscador experimental de cuatro nombres con abstención. El subtitulado sigue desactivado. El detector de despedidas no se integra en la salida. La evidencia respalda una localización parcial bajo supervisión débil. No alcanza para afirmar que el sistema entiende un cambio de significado y lo traduce en una oración nueva.

## Material y exposición

Se auditaron 79 676 cuadros útiles de 25 [signoguías de Parques Nacionales](https://www.argentina.gob.ar/parquesnacionales/audioguias-y-signoguias), siempre con una sola persona visible y continuidad revisada. No se estableció la identidad entre tomas. Se descartaron cuatro ediciones internacionales por reutilización de imagen. Dos repetían la secuencia con trece cuadros de desfase. El mismo control no encontró una reedición cercana entre 136 pares nuevos contra antiguos ni entre 28 pares de la reserva. No se encontraron cuadros centrales idénticos entre los recorridos analizados. Esto no garantiza independencia de sesiones, del encuadre o del personal de producción.

Las 17 guías históricas se usaron en desarrollo. Ocho guías nuevas sumaron 17,55 minutos de prueba. Se conocían sus referencias para seleccionar las preguntas de investigación. Los modelos se fijaron antes de puntuar cada tarea. Los interiores se evaluaron después de las aperturas. El modelo integrado se ajustó después de abrir esos resultados. No se usaron DEV o TEST de LSA-T ni se convocaron personas.

## Bienvenidas

| Lector | Exactas conocidas de 2 | Falsas en 15 aperturas conocidas | Falsas en 8 aperturas nuevas |
|---|---:|---:|---:|
| V27-D | 2 | 2 | 1 |
| V28-R por nombre | 1 | 0 | 0 |
| Corte global | 1 | 0 | 0 |
| V28-G con clasificador lineal | 2 | 0 | 0 |

G conserva las dos frases usadas como positivas de entrenamiento y se abstiene en las ocho aperturas ajenas, seis bienvenidas y dos comienzos de relato. Subir el margen por sí solo hizo perder una frase. Se evitó un error fuera de ajuste, con una muestra pequeña y sin positivos externos de esos dos destinos. El intervalo binomial bilateral exacto del 95 % para cero errores en ocho ensayos tiene límite superior de aproximadamente 37 % bajo independencia. No se probó una tasa cero.

## Del subtítulo al relato continuo

Se distinguieron tres preguntas. La elección forzada recibe un intervalo y debe devolver un nombre entre dos. La detección continua busca en toda la guía y puede abstenerse. La traducción completa requiere expresar en español lo que se predica de ese referente.

| Contraste | Intervalo literal | Con desfase | Barrido sin cortes |
|---|---:|---:|---|
| Cuatro menciones históricas, representación conjunta | 2/4 | 4/4 | Ninguna aceptada |
| Dos menciones históricas desde apoyos de bienvenida | 1/2 | 2/2 | Una localizada y una emisión ajena antes de corroborar |
| Orden invertido entre dos relatos, representación conjunta | 2/4 | 1/4 | Ninguna aceptada |
| Orden invertido con banco más amplio | 3/4 | 3/4 | Una localizada |
| Cuatro menciones nuevas, intervalos amplios de apoyo | 1/4 | 1/4 | Ninguna aceptada |
| Cuatro menciones nuevas, apoyo acotado visualmente en entrenamiento | 1/4 | 2/4 | Una localizada y tres omitidas |

V27-D acertaba 1/4 en las cuatro menciones históricas. El 4/4 de desarrollo se obtiene también con la forma media de la mano. La disponibilidad sola da 2/4. No hay evidencia suficiente para atribuir ese 4/4 al movimiento. El banco más amplio de parques acertó los dos nombres en una de dos rutas. No resolvió ambos órdenes.

La variante enfocada ya estaba declarada al evaluar la reserva. Halló una referencia en una guía distinta de la de apoyo y no produjo detecciones adicionales en los ocho recorridos normales para ese par de nombres. Falló las tres menciones restantes. Responder siempre el nombre mayoritario habría dado 3/4 en elección forzada. La coincidencia aceptada empieza cuatro cuadros después del fin del subtítulo. La otra localizada en desarrollo empieza dieciocho cuadros después. Ambas se acreditan sólo con la regla de desfase. No hay comprobación lingüística de límites exactos.

## Qué cambia al intervenir la mano

En los dos hallazgos se modificaron sólo posiciones observadas. Se mantuvieron máscara y duración. Congelar, invertir o mezclar por separado muñeca, dedos o ambas regiones eliminó cada una de las dos detecciones en las nueve condiciones respectivas. En diez intervalos disjuntos de actividad cercana por guía, las mismas operaciones siempre conservaron la coincidencia original. Un control de dedos introdujo además una detección espuria. Las intervenciones operan sobre poses y pueden crear secuencias antinaturales. Las repeticiones sobre una guía no son ensayos independientes. La pérdida de una respuesta muestra sensibilidad del detector, sin demostrar sustitución correcta por otro significado.

El buscador basado en las bienvenidas produjo dos falsas alarmas en las ocho guías nuevas. Exigir corroboración temporal dejó una. Al examinarla se observó una expansión de 28 a 76 cuadros. Se limitó la relación de duraciones a dos en ambos sentidos y se exigió acuerdo entre componentes. Este ajuste exploratorio posterior, combinado con el segundo par de nombres, dejó dos coincidencias en 15 guías normales ya expuestas. Invertir las 15 guías produjo tres detecciones y desordenarlas, cero. El límite de duración puede perjudicar cambios reales de velocidad. Se reprocesaron tres MP4 íntegros desde cero y se reprodujeron ambos intervalos y una abstención.

## Cierres

En 2587 ventanas de ocho grabaciones el modelo localizó 5/8 cierres, obtuvo 0/8 coincidencias literales y 2/8 parciales. Se emitieron dos cierres fuera de lugar. Un control que siempre asigna el final localizó 6/8 y logró 4/8 parciales. Con cortes dados hubo cero errores en 39 controles frente a uno de V27, pero siguieron faltando los ocho cierres literales. Se rechaza la promoción.

## Reproducción y próxima prueba

El código de inferencia está en slt_lsa.v28_video y slt_lsa.v28_integrated. Los pesos, las predicciones individuales, las referencias y las trayectorias se conservan en el paquete privado. Se verificaron 667 pruebas de proyecto y una reconstrucción desde las poses con coincidencia byte por byte. El siguiente contraste debe incluir nuevas tomas positivas de los cuatro nombres y lugares ajenos. Debe medir rechazo y recuperación a la vez, incluir variación natural de velocidad y exigir que, con igual predicado, el cambio de referente sobreviva en ambas frases en español. Siguen pendientes negaciones, preguntas y traducción de LSA continua abierta.
