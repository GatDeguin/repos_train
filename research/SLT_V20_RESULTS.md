# SLT-LSA V20 · ¿Qué información distingue el programa actual del próximo?

21 de diciembre de 2026 · [Protocolo](SLT_V20_PROTOCOL.md) · [Pruebas posteriores](SLT_V20_COMPLEMENT.md) · [Uso](../tools/slt_lsa/README.md#slt-lsa-v20) · [V19](SLT_V19_RESULTS.md)

**La posición media en intervalos cortos separó seis anuncios sobre tres temas. El modelo que usa desplazamiento acertó tres.** Al invertir las secuencias, el clasificador de posición local conserva exactamente los márgenes, dentro del error numérico. Este resultado es esperable porque el máximo sobre las ventanas de posición media ignora en qué orden aparecen. El experimento identifica una pista de postura. Sigue abierta la atribución del cambio de sentido a un movimiento.

## Material y alcance

La búsqueda continuó en los subtítulos de TRAIN y DEV histórico de LSA-T. Se revisaron 138 videos adicionales. De ellos 90 superaron el barrido automático de todos los cuadros, 74 pasaron además la inspección visual y 67 el filtro de calidad de las poses. De estas últimas se incorporaron 20 al ensayo, junto con 55 tomas previas. La selección final de 75 tomas corresponde a 27 emisiones y 15.645 cuadros, con una sola persona visible señando por toma. No se certificó identidad entre tomas. Las etiquetas proceden del español de referencia. TEST sigue cerrado y no hubo revisión humana de la interpretación.

La comparación de píxeles en los 2.775 pares interiores generó tres alertas en los cuartetos cuarto y quinto. La más intensa se atenúa al quitar los cuadros de un fundido. No se confirmó una reemisión completa. Se midió también qué pasa al retirar del ajuste los dos cuartetos. La referencia temporal se computa dentro del subtítulo y sin el margen de relleno de los MP4. El modelo recibe poses de cuerpo alineadas con los hombros.

## Un mismo tema anunciado en dos momentos

El panel cruza tres temas con dos momentos, en seis tomas de cinco emisiones. Algunos anuncios incluyen cláusulas adicionales. Se excluyen del ajuste las dos emisiones del par evaluado. La posición dentro del programa separa por sí sola los dos momentos. Aunque esa posición no entra al modelo, pueden quedar diferencias de contexto, encuadre y postura. En los 40 casos con referencia temporal, el ajuste excluye la emisión de cada toma. Los seis anuncios forman parte de esos 40, aunque son dos protocolos de exclusión distintos.

| Modelo o control | Aciertos en los seis anuncios | Temas con ambos momentos correctos | Exactitud equilibrada en 40 tomas |
|---|---:|---:|---:|
| V20 por desplazamiento | 3/6 | 1/3 | 63,54 % |
| Postura media de toda la toma | 5/6 | 2/3 | 71,88 % |
| Posición media en ventanas, exploratorio | 6/6 | 3/3 | 63,54 % |
| V20-B combinada, exploratoria | 5/6 | 2/3 | 68,75 % |

Los valores de la tabla se repiten en la reextracción a partir de todos los cuadros de los mismos videos. Al quitar juntas las cinco emisiones del ajuste quedaron 29 tomas de entrenamiento. La posición local conservó 6/6 y V20-B bajó a 4/6. En los 40 casos, 24 referencias se asocian con hoy y 16 con próximo o sus variantes. La postura global acertó 18/24 y 11/16, frente a 17/24 y 9/16 de V20. Esta tarea presupone que la referencia pertenece a uno de los dos grupos.

Se usaron 49 ventanas de 16 pasos sobre 64 posiciones normalizadas. En las seis tomas la ventana candidata de V20 conservó al menos la mitad de solapamiento por intersección sobre unión entre extracciones. En sólo dos se combinan acierto y mayor pérdida del margen correcto al interpolar esa ventana que al interpolar otra de igual largo y energía próxima. Ambas son anuncios del programa siguiente. La combinación V20-B reunió estas condiciones en una toma. En 11 videos con varios intervalos de subtítulo, V20 situó el centro de la ventana en el intervalo esperado en siete y acertó además la clase en cuatro. Los intervalos en español y los rótulos de tema no delimitan una seña.

## Emparejar dos ejecuciones por contenido

Cada uno de seis cuartetos permite tres formas de agrupar las tomas en dos pares. Se eligió la de mínima distancia total, sin desempatar a favor de la referencia. Los tres primeros grupos proponen un núcleo local, dos más son aproximaciones débiles y el sexto un diagnóstico de DEV. Las decisiones binarias de cada par usan un umbral aprendido aparte de la elección forzada de agrupamiento.

| Representación | Grupos de archivo | Grupos al reextraer | Equilibrada por par en archivo | Equilibrada por par al reextraer |
|---|---:|---:|---:|---:|
| V19 reajustada | 4/6 | 4/6 | 50,00 % | 45,83 % |
| V20 | 4/6 | 4/6 | 52,08 % | 45,83 % |
| V20 con tiempo mezclado | 4/6 | 4/6 | 54,17 % | 50,00 % |
| V20 entrenada sólo con cuartetos, exploratoria | 6/6 | 5/6 | 52,08 % | 47,92 % |

La V19 del cuadro usa la geometría y el comparador anteriores con los mismos pares de ajuste que V20. No corresponde al panel de fórmulas de V19. Al reextraer, una muñeca sólo quedó visible para el rastreador en 8 de 55 muestras de una toma. Tampoco alcanzó el mínimo en una segunda lectura a resolución original. Se contabilizan como fallos los tres pares afectados y el cuarteto, sin sustituir observaciones desde la primera ruta.

V20 y V19 resolvieron los mismos cuatro grupos, sólo uno de los tres locales. Seis agrupaciones correctas con el ajuste exclusivo de cuartetos convivieron con apenas 4/12 aciertos en pares de núcleo compartido y 17/24 en cruces de archivo. Al retirar del ajuste los cuartetos cuarto y quinto, equilibrando los dos orígenes de entrenamiento, se obtuvieron 3/6 y 4/6 agrupaciones. En el emparejamiento de los tres temas entre momentos, V20 dejó la asociación correcta quinta de seis por distancia. La ponderación uniforme la situó primera.

## Qué explicaciones sobreviven

En el ensayo posterior con ajuste exclusivo de cuartetos, de las 729 reasignaciones posibles de las parejas de referencia, repitiendo el ajuste con exclusión de emisión, dos igualaron el máximo de archivo y cinco el de la segunda extracción. Los grupos contienen información visual asociada a las referencias. El mismo modelo mantuvo el máximo original al mezclar independientemente los cuadros normalizados en 22 de 32 ensayos de archivo y 24 de 32 de reextracción. La energía media de las muñecas, sin entrenamiento, ya agrupaba 5/6 en archivo y conservaba el resultado al invertir el tiempo. Estas comprobaciones posteriores usan ejemplos conocidos y no constituyen una prueba confirmatoria.

**Decisión.** V20 incumple los dos criterios de avance. Se mantienen V17 como referencia de estabilización y V19 como referencia para los pares. La siguiente prueba necesita material con postura, intensidad y lugar de la emisión equilibrados entre etiquetas y diferencias de dirección u orden observables. Debe medir por separado la decisión individual, la localización y la preservación del resto del mensaje. La salida de traducción y la validación con personas siguen desactivadas.
