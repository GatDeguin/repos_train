# SLT-LSA V18 · Qué cambia en el detector al modificar el movimiento

**21 de diciembre de 2026. Se conserva V17 como referencia.** En TRAIN, V18 redujo la respuesta al movimiento tanto en tomas sin marca de negación como en tomas marcadas. En las tomas de desarrollo histórico, detectó y localizó la marca simultáneamente en menos casos. No se identificó un movimiento que cambie por sí mismo el significado de una oración. La traducción sigue desactivada.

[Diseño principal](SLT_V18_PROTOCOL.md) · [Trayectorias](SLT_V18_MOTION.md) · [Transferencia](SLT_V18_TRANSFER.md) · [Comparación anterior](SLT_V17_RESULTS.md) · [Uso](../tools/slt_lsa/README.md#slt-lsa-v18)

## Experimento principal

Se mantuvo el inventario de 453 tomas de LSA-T de 44 grupos para entrenamiento y 134 de siete emisiones de desarrollo histórico. Una única persona visible señando por toma completa es condición de admisión. No se verificó identidad común entre tomas. Las dos vistas de desarrollo usan las mismas grabaciones. La segunda proviene de la reextracción histórica de MP4. TEST permaneció cerrado y no se convocó a personas para validar.

En cinco rotaciones se ajustó el detector con tres pliegues, se calibró con uno y se puntuó sobre el otro. En desarrollo se promediaron las cinco rotaciones. Se entrenaron 20 modelos, dos semillas por rotación y variante, durante 36 épocas. V18 agregó una pérdida que favorece el aporte de la dinámica dentro del intervalo marcado y penaliza su mayor aporte absoluto en otra toma de la misma emisión sin marca. El control sorteó qué lado del par cumplía cada función en esa pérdida. Hubo 80 intercambios en 126 usos de pares, con una sola semilla para el sorteo. Se reutilizaron los pesos congelados de V17 y su representación estabilizada.

La primera réplica eligió el máximo sin ver subtítulos y un control disjunto de 1,5 segundos de actividad similar. La otra réplica midió cuánto caía el margen global al inmovilizar cada ventana. Se conservaron las detecciones ausentes. Para cada toma se restó la caída en el control de la caída en el máximo. Para cada par se restó el resultado de la toma sin marca del resultado de la marcada. Un valor positivo indica que el modelo dependió más del tramo elegido en la toma marcada. La comparación habla del modelo y usa referencias de subtítulos aproximadas.

| Panel | Media con marca | Media sin marca | Diferencia de V18 [IC 95 %] | Pares positivos | Réplicas invertidas | Atenuación gradual |
|---|---:|---:|---:|---:|---:|---:|
| TRAIN excluido | 0,12386 | 0,07341 | +0,05045 [0,00035, 0,10691] | 25/42 | −0,02290 | +0,0259 |
| DEV archivo | 0,09998 | 0,02943 | +0,07055 [−0,00560, 0,15189] | 6/11 | +0,01937 | +0,0631 |
| DEV MP4 | 0,08427 | 0,09005 | −0,00577 [−0,02742, 0,05624] | 5/11 | −0,00334 | +0,0014 |

Se conservaron todos los pares. Los 42 corresponden a 26 grupos y los 11 a seis. Se ponderaron por par y se remuestrearon grupos enteros 5.000 veces. El intervalo principal apenas excluye cero. Una verificación posterior con un millón de remuestreos dio [−0,00164, 0,10610]. En 187 de los 200 bloques de 5.000, el límite inferior fue cero o menor.

En TRAIN, V17 daba 0,60723 con marca y 1,06170 sin marca. La ventaja emparejada de V18 en la diferencia fue +0,50492 [0,05123, 0,95797] sobre V17 y +0,05338 [−0,03527, 0,14239] sobre el sorteo de roles. Los márgenes tienen escalas distintas. La reducción se produjo en ambas clases. En DEV la diferencia para manos pasó de +0,0670 a −0,0121 en la segunda extracción, y para cara y cabeza de +0,0517 a +0,0099. Las regiones pueden interactuar.

## Buscar el tramo y detectar su función

La preferencia compara dos intervalos conocidos. El máximo libre busca por toda la toma y acierta si su centro cae en el fragmento marcado del subtítulo. El resultado conjunto exige además que el detector reconozca la negación en esa toma. El control de mezcla permuta los cuadros antes de calcular las características.

| Panel y variante | Preferencia | Con mezcla | Máximo libre | Detección y máximo |
|---|---:|---:|---:|---:|
| TRAIN V17 | 40/56 | 23/56 | 22/56 | 6/56 |
| TRAIN V18 | 27/56 | 25/56 | 25/56 | 6/56 |
| TRAIN sorteo | 32/56 | 26/56 | 22/56 | 5/56 |
| DEV archivo V17 | 8/11 | 7/11 | 8/11 | 6/11 |
| DEV archivo V18 | 7/11 | 9/11 | 8/11 | 2/11 |
| DEV archivo sorteo | 6/11 | 7/11 | 7/11 | 3/11 |
| DEV MP4 V17 | 10/11 | 7/11 | 8/11 | 5/11 |
| DEV MP4 V18 | 6/11 | 9/11 | 7/11 | 3/11 |
| DEV MP4 sorteo | 7/11 | 8/11 | 7/11 | 2/11 |

El 44,64 % de máximos de V18 en TRAIN es prácticamente la cobertura esperada si se eligiera una ventana uniformemente dentro de cada toma, 44,76 %. La referencia equivalente en DEV es 41,96 %. El contraste continuo de preferencia dentro de la toma marcada menos el de la toma sin marca dio +0,0643 en TRAIN, +0,1777 en DEV archivo y +0,2939 en MP4. Al mezclar cuadros dio +0,0119, +0,0515 y +0,0809. Estas medias pueden estar dominadas por unos pocos casos.

En una comparación adicional que iguala postura, duración, posición temporal, visibilidad y actividad con tolerancias prefijadas, V18 satisface las tres preferencias simultáneas en 7 de 25 casos de TRAIN frente a 11 de V17. En DEV MP4 las tres variantes empatan en 5 de 9. Los siete aciertos parciales de V18 al comparar objetivo con movimiento de otra toma proceden de dos de los cuatro grupos. No se encontraron pares mínimos verificados al buscar predicados repetidos. Los más cercanos cambian también el argumento, la modalidad u otro componente.

### Clasificación de la toma completa

Las cifras de pares exigen marcar la positiva y rechazar la negativa de la misma emisión. Son paneles distintos de la prueba temporal.

| Panel | Negación V17 → V18 | Exactitud balanceada | Pregunta V17 → V18 | Exactitud balanceada |
|---|---:|---:|---:|---:|
| TRAIN excluido | 26 → 24 de 94 | 57,44 → 57,89 % | 7 → 10 de 49 | 54,42 → 55,15 % |
| DEV archivo | 9 → 3 de 21 | 65,20 → 46,91 % | 0 → 1 de 9 | 49,58 → 54,72 % |
| DEV MP4 | 5 → 5 de 21 | 56,95 → 52,23 % | 0 → 2 de 9 | 49,58 → 60,28 % |

Las preguntas se midieron como diagnóstico global. El pequeño número de pares y la ausencia de evidencia local suficiente impiden asignarles una trayectoria específica.

## Dos pistas concretas

El ensayo adicional V18-M aprendió pesos sobre 16 trayectorias bidimensionales. En tres ajustes dominó el movimiento lateral de la nariz sobre el eje de los ojos. En dos dominó el de la muñeca sobre el eje de los hombros. La primera medida es una aproximación visual que también puede cambiar por el seguimiento de los ojos. Se requerían cuatro coincidencias. En TRAIN, el canal principal elegido en cada ajuste obtuvo 23/42 contrastes favorables con media −0,0113. El conjunto de trayectorias obtuvo 23/42 con media −0,0940 [−0,4408, 0,2122]. La ventaja del conjunto sobre velocidad fue +0,2674 [−0,0432, 0,5738] y sobre mezcla +0,0161 [−0,5443, 0,5109].

Se retiraron las 98 tomas de TRAIN y las 22 de DEV del ensayo temporal de negación. En otros pares de toma completa del archivo se midió qué lado tenía mayor amplitud de inversiones de dirección en su percentil 90. No se entrenó otro clasificador. Los grupos y los antecedentes de exposición pueden coincidir con los del ensayo anterior.

| Panel de negación | Nariz | Velocidad | Mezcla | Muñeca | Velocidad | Mezcla |
|---|---:|---:|---:|---:|---:|---:|
| TRAIN, 45 pares | 28 | 27 | 30 | 23 | 28 | 23 |
| DEV archivo, 12 pares | 8 | 7 | 4 | 5 | 9 | 8 |
| DEV MP4, mismos 12 | 9 | 6 | 4 | 7 | 7 | 9 |

En pares de pregunta se obtuvieron 27/48, 4/9 y 5/9 para nariz y 21/48, 3/9 y 5/9 para muñeca. En TRAIN, la ventaja de la nariz para negación frente a pregunta fue 5,97 puntos porcentuales con intervalo de −17,11 a +28,94. Ninguna pista cumplió el criterio de selectividad. En DEV la nariz merece seguimiento, pero son sólo cuatro grupos históricos y el orden real no superó la mezcla en TRAIN.

## Qué llega al español

Se mantuvo fijo el generador V17-T y se cambiaron sólo los tramos intervenidos. El conjunto de las dos semillas reprodujo una marca negativa junto a la palabra siguiente del fragmento de referencia en 15 de 42 tomas de ajuste. Al congelar la ventana de V18 perdió seis de esos vínculos exclusivamente en la propuesta, tres sólo en el control, cinco en ambos y uno en ninguno. Con V17 fueron tres, dos, cuatro y seis. **Ninguna pérdida selectiva conservó literalmente el resto de la oración.** En desarrollo el generador ya daba 0/11 vínculos correctos antes de intervenir, en ambas rutas. Su texto cambió en las 22 tomas al intervenir el máximo y también al intervenir el control. No existe una línea de base correcta desde la cual demostrar ese cambio de significado.

## Reproducción y decisión

Los 20 ajustes reprodujeron parámetros y pérdidas. Pasaron 471 pruebas de la suite, 21 nuevas. Un recálculo independiente con NumPy cotejó 136.476 valores de curvas y márgenes y 6.144 caídas en la prueba de pares, con máximos errores absolutos de 0,00000477 y 0,00000191. Las dos selecciones de tiempo coincidieron. Se conservaron los resultados por toma, la inspección de un MP4 original con dos modos de seguimiento y el visor de trayectorias en la entrega privada.

Cinco condiciones fallaron. La ventaja sobre roles sorteados fue incierta, el contraste se invirtió entre réplicas, bajaron los aciertos conjuntos en las dos vistas de DEV y el contraste en MP4 fue negativo. Se conserva el método de auditoría. El próximo paso con valor lingüístico requiere pares naturales que mantengan predicado, argumentos, modalidad y contexto y cambien sólo la propiedad bajo prueba, junto con repeticiones que conserven el significado aunque varíe la expresión. La confirmación requiere una grabación reservada. No se activa la traducción ni la validación humana.
