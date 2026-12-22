# V29 · Diagnóstico posterior a la apertura

La apertura A devolvió dos abstenciones. Los candidatos quedaron bien ordenados en las dos vistas pero la postura media bastaba. Las variantes siguientes son exploratorias. Se vieron las consultas, se exploraron pesos, largos y ventanas de entrenamiento con sus errores y se miraron los seis controles de apertura. Esos resultados son de desarrollo aun si las plantillas proceden de tomas distintas.

B selecciona prototipos breves de dirección temporal normalizada. Las posiciones medias no determinan el nombre. El detector de bienvenida de B todavía puede responder a valores extrapolados antes del inicio de la actividad. C lo reemplaza por prototipos bilaterales acotados en ocho guías y exige que cada mano esté presente en cinco de nueve muestras como mínimo. C recupera el contraste con dos nombres y su intercambio, pero produce dos falsas alarmas interiores. La versión simultánea de cuatro nombres con un umbral común falla en ambos casos del par principal.

## Cuarta variante

Se congela D para evaluar simultáneamente los cuatro destinos. Se resta del máximo de cada uno su percentil 99,95 de similitud en 38.726 ventanas observables del ajuste y la calibración. Las ventanas se superponen. Se excluyen los comienzos y un margen alrededor de las plantillas. El nivel se eligió mirando los resultados anteriores y la cola de estos datos. Se exige exceso positivo y 0,01 de ventaja. La decisión es individual con acuerdo de ambos rastreos. Se mantienen las intervenciones ya fijadas, el panel de presencia y ausencia, el barrido a paso de 100 cuadros en las diez guías y, aparte, un barrido más denso a paso de 20. La comparación directa con C conserva las ocho guías originales.

Se probará además el mismo lector congelado sobre los mismos cuatro comienzos con dos cambios pequeños del recorte horizontal en los MP4, manteniendo máscaras y tamaño de entrada. Son controles de sensibilidad. No aportan observaciones independientes. Se conservan errores y silencios, sin elegir el mejor recorte. La promoción sigue bloqueada por el carácter posterior del diagnóstico.

Huella de fit_d.json

```
ec91887c9747adc976681570b55b24b1a9366410f9092abb64a3475483c91c8d
```

## Verificación final de desarrollo

D recuperó las cuatro oraciones en su encuadre original pero perdió tres repeticiones al desplazar el recorte. No sostuvo un intercambio y respondió ante desplazamientos de control. Se cierra E antes de puntuar su salida final. Un clasificador logístico bilateral con ejemplos de interior e inversiones exige una puntuación superior a ln(9). Los prototipos centrados se confrontan con el percentil 99,9 del fondo. Al nivel se suma un tercio de la diferencia positiva entre la similitud de los dos apoyos intercalados y ese percentil. Se exige exactamente un destino por encima de su nivel y acuerdo de los dos rastreos. Todos los hiperparámetros son posteriores a la prueba A. Se mantiene el panel de D. Se agregan recortes a 24 píxeles en ambas direcciones y los doce trasplantes dirigidos entre los cuatro destinos, incluyendo los ocho cruces entre parques. Los controles y trasplantes se reportan incluso si fracasan.

Huella de fit_e.json

```
49ceeddc7a3126e0433399f0948084c67f45eb286559421698f5e2613f503468
```
