# SLT-LSA V10 · Qué recupera del video y qué se pierde al traducir

**20 de diciembre de 2026. Decisión de investigación.** El detector superó los dos controles léxicos previstos. El traductor resolvió **0 de 39 contrastes principales y 0 de 32 de reserva**. El F1 de contenido bajó en la prueba principal frente a V9-C. Sigue deshabilitada la publicación de subtítulos y se mantiene la restricción de no convocar personas. La evidencia disponible tampoco habilita la traducción inversa o el avatar.

La señal más clara aparece al comparar dos videos. En 37 pares con palabras exclusivas en ambos lados, el detector prefirió la asociación correcta entre palabra y video un 63,72 % de las veces, promediando por par. Al ocultar los puntos detallados de las manos el valor cayó a 50,48 %. En cambio, la frase que el sistema generó con la entrada vacía apareció también en 26 de 78 videos reales de esa prueba. No hay una traducción fiable sobre la que construir una aplicación de cámara.

## Qué se entrenó y cómo se tomó la decisión

El [contrato](SLT_V10_PROTOCOL.md) quedó registrado en a1f67bd3f2abfe5143a90395a56c2553526061fd antes de entrenar los detectores. El código principal quedó en fcbac521c3724351786eaa50c1466a935fe90ff3. La [guía](../tools/slt_lsa/README.md#slt-lsa-v10) incluye los comandos para repetir el ciclo. El paquete privado conserva pesos, decisiones, descartes, controles, textos y puntuaciones. El programa exige un directorio nuevo para una réplica completa y verifica el historial antes de cerrar el ciclo.

Se comprobaron 6.744 secuencias de pose de 50 emisiones de TRAIN, 1.035.430 muestras a 16 Hz, unas 18 horas nominales. El manifiesto de V5 admite tres clips menos que la partición original de 6.747. Se recuperaron 6.376 secuencias y se reutilizaron 368 locales. La adquisición verificó 16.922.666.616 bytes en 1.769 segundos. Las 365 secuencias de V9 se incorporaron una sola vez en cada nivel. No se volvió a extraer RGB de todos los clips de TRAIN.

Se entrenaron dos detectores con 81.963 parámetros cada uno. Usan posiciones y movimiento de manos, cuerpo y cara en ventanas de 250 ms, con contexto temporal. Uno promedia todas las ventanas. El otro da más peso a regiones de mayor evidencia. Cada ajuste duró 18 épocas. Las salidas son 361 formas recurrentes de los subtítulos más las marcas de negación y pregunta. Las etiquetas son débiles. Se desconoce si una palabra corresponde a una seña identificable.

| Clips únicos | Agregación | Palabras exclusivas | Negación | Pregunta | Decisión en desarrollo |
|---:|---|---:|---:|---:|---|
| 832 | Media | 52,76 % | 13/23 | 12/23 | Descartar |
| 832 | Local | 52,98 % | 12/23 | 17/23 | Conservar |
| 1.775 | Local | 50,72 % | 13/23 | 12/23 | Descartar |
| 3.189 | Local | 59,44 % | 13/23 | 18/23 | Conservar |
| 6.744 | Local | 58,60 % | 13/23 | 14/23 | Descartar |

Se eligió con la semilla 61201 en 46 pares de desarrollo histórico, 45 informativos para palabras. Se exigió una ganancia mínima de un punto y una pérdida máxima de tres puntos en la media de los dos indicadores. La comparación de arquitecturas en 832 clips fue muy ajustada. No permite concluir que la agregación local sea superior en general. La inferencia final promedia los puntajes corregidos de 61201, 61202 y 61203. Otra ejecución reasignó al azar las etiquetas de TRAIN.

El generador de español, entrenado durante 22 épocas sobre los 6.744 textos, recibe hasta 16 formas candidatas y los dos indicadores. La red de cámara usa sólo geometría. Se probaron aparte un especialista que combina manos, cabeza, imagen y contexto de 365 clips, y un generador directo con atención temporal sobre las 1.775 secuencias del segundo nivel. Ninguno participa en la elección primaria.

## Qué señal se sostiene

Al puntuar, cada palabra que aparece sólo en un subtítulo del par favorece al clip con puntaje mayor. Un empate vale medio. Se promedia por par. La prueba de especificidad compara las diferencias entre dos palabras exclusivas de lados opuestos. Así se cancela una subida uniforme de todos los puntajes de un clip. Se conservó la medida previa y se contó también como empate cualquier diferencia de hasta 0,00001. Esta tolerancia no cambió los aciertos léxicos principales o del desarrollo adicional.

| Condición | Palabras en desarrollo adicional | Palabras en prueba | Especificidad en prueba | F1 de contenido en prueba |
|---|---:|---:|---:|---:|
| Video real | 52,24 % | 56,27 % | 63,72 % | 1,71 |
| Sólo duración y disponibilidad de puntos | 49,50 % | 52,59 % | 54,87 % | 2,29 |
| Etiquetas de ajuste permutadas | 49,40 % | 45,26 % | 49,07 % | 1,45 |
| Tiempo invertido | 51,62 % | 54,83 % | 61,61 % | 1,73 |
| Cuadros mezclados | 50,65 % | 52,68 % | 58,83 % | 1,91 |
| Sin puntos detallados de manos | 50,85 % | 53,39 % | 50,48 % | 2,23 |
| Sin puntos de cara | 51,46 % | 55,63 % | 59,04 % | 1,29 |
| Recorte de hasta siete muestras por extremo | 50,53 % | 60,97 % | 63,96 % | 1,29 |

El desarrollo adicional aporta 92 pares y la prueba 39, con 1.025 y 284 decisiones léxicas respectivamente. Para especificidad quedaron 89 y 37 pares. En prueba se superó el control de disponibilidad en 3,68 puntos de ordenamiento. La ventaja sobre la inversión fue pequeña. En la reserva V8 la inversión alcanzó 54,64 % frente a 52,32 % real. La evidencia sobre orden temporal es inconsistente.

Las manos conservan información útil para la comparación. Al ocultarlas quedan las muñecas del esqueleto corporal. La entrada vacía y la estática anulan el movimiento por construcción. La permutación de hipótesis prueba correspondencia por índice. Ninguna de estas intervenciones equivale a una persona que cambia el significado de una frase de manera natural. El especialista multimodal usa contexto calculado previamente, por lo que sus controles temporales no eliminan todo el contexto original.

### Dependencia de la emisión

La prueba principal tiene tres emisiones con 33, 5 y 1 pares. El ordenamiento alcanzó 55,03 %, 62,33 % y 66,67 %. Sin la dominante quedan seis pares con 63,05 % y F1 de contenido de 3,13. La fracción de inversiones de signo por emisión con resultado tan favorable como el observado fue 1/8 en prueba y 30/128 en desarrollo adicional. Es una sensibilidad descriptiva, con muy pocas emisiones para una afirmación poblacional. Sin la emisión dominante de reserva queda un par con 25 % de ordenamiento.

Las tres semillas individuales alcanzaron 54,76 %, 56,11 % y 57,08 % en el ordenamiento principal. En los 18 pares donde ambos clips cumplieron el filtro de cobertura manual y longitud, el ensamble llegó a 62,18 %, con F1 de contenido de 2,80, WER de 101,33 % y cero contrastes. La muestra filtrada cambia de composición. El resultado principal incluye todos los clips para no premiar la abstención.

### Localización temporal

El [ensayo de oclusión](SLT_V10_LOCALIZE.md) eligió la forma y la ventana con una semilla sin leer el subtítulo. Las otras dos midieron la pérdida de puntaje al borrar esa ventana frente a otra de actividad y duración comparables. Hubo 171 controles emparejados entre 217 clips de las cinco vistas de prueba. La forma preferida coincidió literalmente con el subtítulo en 19 de 217, frente a una expectativa de 6,44 % al permutar dentro de la emisión. Sólo 14 de esos 19 casos tuvieron control comparable.

El efecto medio sobre el puntaje fue 0,534 en esos 14 casos y 0,170 en los 157 sin coincidencia. También hay respuesta al borrar movimiento cuando la palabra predicha es incorrecta. En la prueba principal sólo dos coincidencias permitieron la comparación. La forma más elegida fue «lo», en 35 de los 78 videos principales. El resultado muestra sensibilidad localizada y una fuerte concentración en formas frecuentes. Sigue sin identificar el intervalo de una seña concreta.

## Traducción libre y errores críticos

F1 de contenido se expresa de 0 a 100. WER es la cantidad de ediciones dividida por la longitud de la referencia en palabras. Una salida vacía obtendría 100 % de WER. Los valores históricos son medias de tres semillas de [V6 a V9](SLT_V9_RESULTS.md). V10 se presenta también con las semillas separadas para distinguir el efecto del ensamble. Las comparaciones entre sistemas cambian simultáneamente varias piezas.

| Modelo | F1 prueba | WER prueba | F1 reserva V8 | WER reserva V8 | Contrastes completos |
|---|---:|---:|---:|---:|---|
| V6-B | 1,82 | 102,03 % | 1,11 | 100,56 % | 0/39 y 0/32 |
| V7-T | 2,11 | 103,34 % | 2,27 | 102,21 % | 0/39 y 0/32 |
| V8 | 2,66 | 104,96 % | 2,02 | 103,03 % | 0/39 y 0/32 |
| V9-C | 2,38 | 101,03 % | 2,14 | 102,34 % | 0/39 y 0/32 |
| V10, media de semillas | 1,36 | 100,21 % | 1,85 | 100,17 % | 0/39 y 0/32 |
| V10, ensamble elegido | 1,71 | 99,38 % | 2,36 | 99,87 % | 0/39 y 0/32 |
| V10 con especialista multimodal | 1,08 | 99,07 % | 1,33 | 98,18 % | 0/39 y 0/32 |
| V10 directa, una semilla | 1,12 | 107,03 % | 1,06 | 106,23 % | 0/39 y 0/32 |
| V10 con corrección descartada | 2,97 | 105,79 % | 3,44 | 111,17 % | 0/39 y 0/32 |

El evaluador automático distinguió estructuras en 26 de 39 pares principales y 27 de 32 de reserva. Con los subtítulos originales recuperó todos los pares evaluables y al invertirlos no recuperó ninguno. La exigencia de coincidencia gramatical puede penalizar paráfrasis. En la prueba principal tampoco hubo aciertos completos por clip ni un par en que ambas hipótesis tuvieran mayor similitud estructural con su propia referencia que con la opuesta.

- Entre las 21 referencias negativas se generaron dos marcas correctas y se omitieron 19. Se preservó el núcleo negado en 0 de 15 clips analizables. El F1 de la marca cayó de 27,14 en V9-C a 17,39.
- Se generaron preguntas completas en 13 de 18 clips interrogativos y también en 40 de los 60 restantes. No se conservó el tema en ninguna de las 18 preguntas. En los 64 clips de reserva sin interrogaciones de referencia aparecieron 42 preguntas.
- En la comparación relativa, el detector principal acertó 13/21 negaciones y 9/18 preguntas. A umbral de probabilidad 0,5 no activó ninguna de las dos marcas. El especialista elegido en desarrollo obtuvo 8/21 y 10/18, respectivamente. El generador puede producir marcas por su propia distribución de español aunque el detector tenga baja confianza.
- La hipótesis «¿empezamos? empezamos» apareció ante la entrada vacía y en 26 clips principales. Sólo hubo 35 textos distintos. El primer par de ajuste de V9-C, que distinguía Etios de Yaris, se perdió en V10. Su vocabulario ya no representa ambos nombres. V10 no debe sustituir el resultado histórico ni siquiera para esa demostración limitada.

Se probaron 23 correcciones del generador en el piloto de desarrollo de 832 clips. Ninguna cumplió las condiciones conjuntas. La candidata exploratoria elevó F1 de 0,94 a 1,94, redujo las preguntas falsas de 47 a 5 y las correctas de 16 a 7. WER empeoró de 99,60 % a 105,17 %. Se congeló para diagnóstico y se conservó la salida original. La tabla muestra lo que ocurre al trasladarla al detector elegido.

## De los MP4 al texto

La evaluación principal verificó por huella los MP4, sus poses, las características extraídas y los tensores combinados. Se repitió el seguimiento local desde cero con MediaPipe sobre dos MP4 de ajuste y los primeros 16 clips de prueba. Las dos frases de ajuste fallaron. En prueba superaron el filtro 12 clips de 16, con cuatro pares completos. Los cuatro rechazos ocurrieron en pantalla dividida.

Se ensayó por separado cada mitad en esos cuatro rechazos, eligiendo la de mayor cobertura manual sin leer subtítulos. En los cuatro casos ganó la derecha con cobertura de 59,42 %, 53,81 %, 61,62 % y 92,65 %. La disponibilidad subió a ocho pares completos y los aciertos semánticos siguieron en cero. El WER, contando el silencio en las abstenciones, pasó de 98,43 % a 99,48 %. Este ensayo posterior a la inspección de los cuadros no acredita identidad del señante. La recuperación queda fuera de la ruta predeterminada.

En el primer MP4 se verificó que la interfaz devolviera una hipótesis nula por defecto y sólo mostrara texto con la opción experimental. Todo el ensayo usa clips ya segmentados. No se midió traducción causal en vivo, desempeño de celular ni latencia de extremo a extremo.

## Separar la detección de lo que puede expresar el generador

Se congelaron las salidas antes de calcular las métricas. Después se reemplazaron algunas entradas del generador por indicadores perfectos derivados del subtítulo. Estos diagnósticos disponen de información que una cámara no tiene.

| Entrada al generador | F1 prueba | F1 reserva V8 | Aciertos semánticos en ambas |
|---|---:|---:|---:|
| Sólo predicciones del video | 1,71 | 2,36 | 0 |
| Marcas de negación y pregunta correctas | 0,61 | 2,77 | 0 |
| Formas léxicas correctas del inventario | 39,86 | 44,45 | 0 |
| Todas las 363 etiquetas correctas | 39,13 | 44,46 | 0 |

Las etiquetas perfectas conservan sólo la presencia de ciertas palabras, sin orden ni vínculo entre participantes y acciones. Con ellas el generador recuperó apenas un núcleo negativo de 15 y parte del tema en 5 de 18 preguntas de prueba. En los 360 clips del panel de ajuste, el video produjo tres frases exactas y el generador con todas las etiquetas correctas produjo 41, sin un contraste completo entre los 65 evaluables. Entrenar exclusivamente el detector dejaría sin resolver este problema.

### Qué información conviene conservar

Se ejecutó otro diagnóstico sólo con los 360 subtítulos de ajuste. Se suprimieron palabras manteniendo las restantes en su orden y conservando la puntuación original. Según el caso se devolvieron palabras elegidas por relación gramatical o la misma cantidad por clip al azar.

| Proyección de la referencia | Palabras conservadas | Pares completos de 65 evaluables |
|---|---:|---:|
| Referencia completa | 2.892 | 65 |
| Inventario léxico, palabras frecuentes y negaciones | 2.002 | 0 |
| Todo el vocabulario de salida de V10 | 2.487 | 5 |
| Inventario más núcleo negado y contenido interrogativo | 2.171 | 1 |
| Anterior más acciones, argumentos, referentes y cantidades con su núcleo | 2.631 | 37 |
| Mismo presupuesto que la anterior, restitución al azar | 2.631 | 15, 14 y 19 |

Los 37 aciertos son una **prueba de conservación de texto de referencia**. No se aprendió a reconocer esos elementos en video. La selección y la evaluación emplean el mismo analizador sintáctico, una ventaja para las formas seleccionadas. Antes de entrenar otra red visual corresponde comprobar la composición con un evaluador alternativo y sin transmitir a la salida el orden original.

## V10.1 y V10.2 · Una hipótesis alternativa descartada

La [validación interna de V10.1](SLT_V10_WITHIN.md) separó las 50 emisiones de TRAIN en cinco pliegues. Se formaron 3.272 pares disjuntos dentro de emisión por duración, sin consultar sus palabras. Fueron elegibles 3.004 para la comparación léxica bilateral. El vocabulario estaba fijado con las frecuencias de todo TRAIN. La prueba estudia asociación con formas ya incluidas en el inventario.

| Regresión | Especificidad léxica | Negación, 765 pares | Pregunta, 510 pares |
|---|---:|---:|---:|
| Geometría y movimiento | 64,24 % | 63,40 % | 64,71 % |
| Centrado por emisión en el ajuste | 64,08 % | 63,73 % | 64,12 % |
| Etiquetas permutadas dentro de emisión | 50,27 % | 50,33 % | 49,80 % |
| Duración y disponibilidad | 53,75 % | 52,35 % | 46,86 % |

El centrado perdió frente a la base en los cinco pliegues. La diferencia fue −0,16 puntos, con percentiles 2,5 y 97,5 de −0,55 y +0,20 puntos al remuestrear emisiones 5.000 veces. En un control posterior se excluyeron pares con alguna referencia idéntica al ajuste o con cinco palabras consecutivas compartidas. Entre los 2.045 pares elegibles restantes de 49 emisiones, la base alcanzó 60,94 %, el centrado 60,74 %, el barajado 50,15 % y la disponibilidad 53,48 %.

Se fijó la [comprobación V10.2](SLT_V10_BRIDGE.md) antes de consultar los resultados externos de V10. Los cuatro modelos se ajustaron una vez sobre todo TRAIN. Se usó el mismo generador de español con una conversión simple de puntuaciones a probabilidades sin calibración adicional.

| Panel | Especificidad base lineal | Etiquetas permutadas | Disponibilidad | Especificidad V10 | F1 lineal |
|---|---:|---:|---:|---:|---:|
| Desarrollo adicional | 60,80 % | 50,39 % | 50,23 % | 53,24 % | 1,21 |
| Prueba principal | 53,27 % | 53,61 % | 57,51 % | 63,72 % | 1,27 |
| Reserva V8 | 59,68 % | 49,37 % | 45,77 % | 54,77 % | 1,38 |

La alternativa lineal no superó los controles en la prueba principal y falló en la traducción. No se promueve. El 64,24 % de la validación cruzada interna sobre poses no debe presentarse como rendimiento de traducción ante la cámara.

## Alcance, verificación y siguiente ciclo

Se sellaron 493 clips distintos sin solapamiento de claves con el ajuste. Se verificó la separación por emisión de ajuste, desarrollo y prueba. No hay identidades certificadas de señantes. Estos paneles incluyen material histórico y múltiples fragmentos de pocas emisiones. No hay base para afirmar generalización a una grabación completamente nueva o a una persona desconocida.

| Panel | Clips | F1 de contenido | WER | Pares completos |
|---|---:|---:|---:|---:|
| Desarrollo de selección | 92 | 1,36 | 105,37 % | 0/46 |
| Desarrollo adicional | 184 | 0,73 | 97,79 % | 0/92 |
| Prueba principal | 78 | 1,71 | 99,38 % | 0/39 |
| Prueba adicional | 26 | 0,55 | 96,55 % | 0/13 |
| Reserva V8 | 64 | 2,36 | 99,87 % | 0/32 |
| Reserva V9 | 10 | 0,00 | 98,97 % | 0/5 |
| Clips adicionales V10 | 39 | 3,50 | 99,85 % | Sin pares predefinidos |

Los 39 clips adicionales provienen de cuatro emisiones conocidas y 38 están a menos de 0,1 segundos de material histórico. Suman 441,53 segundos. No hay marcas de negación o pregunta en las referencias según el criterio empleado. Se inventaron una negación y 17 preguntas completas. Las combinaciones posibles de dos clips de la misma emisión reutilizan los mismos datos. Se excluyen de la prueba de contraste.

Se repitió la inferencia de la entrada real en orden inverso y lotes de siete. Se cotejaron los textos del ensamble y la ruta directa, y los puntajes de las semillas, el ensamble y el especialista. El recuento independiente basado en NumPy coincidió en 1.135 comprobaciones de 83 series. Incluye ordenamiento por indicador, coincidencias exactas, F1 y WER. La estructura lingüística sigue bajo la evaluación automática de V8. Los 291 tests de software comprueban implementación y controles, sin certificar competencia lingüística.

**Próxima decisión.** Entrenar en emisiones separadas de TRAIN un generador de español con información de acciones, participantes, cantidad y referente, alcance de negación y tema de pregunta. Comparar contra la misma cantidad de palabras sin relación explícita. Intercambiar roles y mover la negación como controles negativos. Exigir primero que el generador conserve los contrastes cuando recibe relaciones correctas sin ver la oración original. Sólo después medir cuánto cae al reemplazarlas por evidencia visual. Conservar la prueba de ajuste de V9-C y buscar una emisión independiente para el hito final. No reutilizar estos paneles como reserva inédita.
