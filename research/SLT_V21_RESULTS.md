# SLT-LSA V21 · Qué traduce el modelo cuando cambia la grabación

**Decisión del 21 de diciembre de 2026. Se descarta el candidato de traducción.** El bucle entrenó cinco candidatos y eligió una red con atención temporal. El control que sólo conocía la duración la superó en F1 de contenido y en error de palabras en las dos lecturas de los 134 videos históricos. **V15-T sigue siendo el comparador de traducción.** Ninguna versión es apta para subtítulos públicos. Se mantuvieron cerradas la partición TEST y la validación humana.

[Protocolo inicial](SLT_V21_PROTOCOL.md) · [Comprobación posterior](SLT_V21_FOLLOWUP.md) · [Reproducción](../tools/slt_lsa/README.md#slt-lsa-v21)

## Qué cambió en el ciclo

Las versiones iniciales separaron observación, trayectorias y unidades recurrentes. V6–V8 mostraron que añadir gestos no manuales podía mejorar una métrica sin resolver negaciones o preguntas. V9–V13 separaron la reconstrucción con pistas de la generación sin pistas. V14–V18 aportaron control de una persona por toma, estabilidad de la representación y pruebas de localización. V19 reconoció fórmulas y falló con frecuencia al cambiar el tema. En V20 la postura explicó aciertos que parecían depender de la dirección.

Por eso V21 genera español sin recibir texto, opciones, programa, identidad ni la otra toma. Compara cada candidato con controles de la señal y evalúa por separado coincidencia de palabras, significado de los dos lados de cada contraste y estabilidad entre extracciones. Un resultado de clasificación de V17–V20 no es comparable directamente con esta generación.

Se admitieron 708 tomas de LSA-T de 54 emisiones, con una sola persona visible señando durante cada toma según revisión y control de continuidad. No se certificó una identidad común entre videos. Las 568 de TRAIN pertenecen a 47 emisiones agrupadas en 44 grupos. Son las 453 originales más 115 adicionales. Se excluyeron cuatro posibles incorporaciones por reemisión. Las 134 de DEV histórico y otras seis de dos de las mismas siete emisiones quedaron fuera del entrenamiento. No queda una reserva inédita en este experimento. Los subtítulos proporcionan supervisión débil y los límites de toma ya están disponibles.

### Búsqueda en TRAIN

Se reservaron nueve emisiones completas, 109 tomas, dejando 459 para ajustar. La primera regresión con núcleos de postura y evolución temporal perdió frente a la mezcla. El bucle aumentó el peso de la dirección y luego probó concentrar y suavizar los votos de palabras. En cada paso guardó las salidas y el resultado de aceptar o descartar el cambio. La red usa ventanas de 24 muestras a 16 Hz, 432 mediciones estabilizadas de V17, convolución, atención y un decodificador GRU. Entrena también distribución léxica y longitud. La puntuación combina contenido, diferencia frente al control más fuerte, bigramas y error de palabras. Se agota el límite de tres modificaciones. Los valores negativos se usan para ordenar candidatos.

| Candidato | F1 contenido | Margen mínimo en puntos | WER | Puntuación |
|---|---:|---:|---:|---:|
| Núcleos, inicio | 1,09 % | −0,13 | 107,24 % | −0,09740 |
| Mayor peso de dirección | 1,35 % | +0,02 | 106,65 % | −0,09277 |
| Votos concentrados | 1,27 % | +0,45 | 108,94 % | −0,09161 |
| Votos suavizados | 1,34 % | +0,07 | 103,55 % | −0,08875 |
| **Red elegida** | **2,69 %** | **+0,62** | 109,16 % | **−0,07398** |

Ninguno acertó una oración completa en esas 109. La elección se cerró antes de la evaluación externa al ajuste. La primera semilla fue 2101 y la segunda 2102. Publicar sólo el mejor resultado que apareció al abrir DEV habría cambiado la comparación.

## Traducción en los mismos 134 videos

Las dos rutas procesan las mismas tomas. Hay 1.998 palabras de referencia. La F1 cuenta coincidencias de palabras de contenido por toma después de excluir 18 voces frecuentes. La WER es el cociente entre ediciones y palabras de referencia, y supera el 100 % cuando hay suficientes inserciones. Los indicadores de exactitud comparan palabras y signos interrogativos normalizados. Las versiones históricas usan 453 ejemplos. Los modelos nuevos usan 568 salvo donde se aclara.

| Sistema o control | F1 archivo | WER archivo | F1 MP4 | WER MP4 |
|---|---:|---:|---:|---:|
| V15-T | 1,30 % | 105,36 % | 1,07 % | 107,31 % |
| V16-T | 0,19 % | 119,22 % | 0,36 % | 112,66 % |
| V17-T | 0,41 % | 129,18 % | 0,34 % | 124,32 % |
| **V21 elegida** | **0,48 %** | **111,16 %** | **0,47 %** | **112,71 %** |
| V21 con 453 | 0,95 % | 118,82 % | 0,85 % | 119,47 % |
| V21 segunda semilla | 0,75 % | 115,92 % | 0,73 % | 113,41 % |
| V21 con núcleos | 1,13 % | 107,11 % | 1,46 % | 107,01 % |
| Sólo duración | 1,81 % | 97,05 % | 1,81 % | 97,05 % |
| Postura sin orden | 1,26 % | 114,31 % | 1,18 % | 115,02 % |
| Cuadros mezclados | 2,01 % | 140,64 % | 1,71 % | 140,14 % |
| Entrada vacía de igual duración | 1,07 % | 105,91 % | 1,07 % | 105,91 % |

**Qué se sostuvo.** Las salidas de V21 para una misma toma fueron menos variables entre extracciones. La distancia de edición normalizada, con igual peso por emisión, bajó de 67,55 % en V17-T a 56,58 % en V21. Coincidieron las dos salidas en 8/134 frente a 1/134. En los 134 videos V21 generó texto en todos los casos. Aumentar TRAIN de 453 a 568 redujo el error de palabras de esta red y disminuyó su F1 de contenido. La comparación mide el sistema completo, incluido el cambio de vocabulario e inicialización.

**Qué falló.** En archivo la diferencia de F1 frente a V15-T fue −0,82 puntos, con intervalo descriptivo del 95 % de −2,50 a −0,18. En MP4 fue −0,61 puntos, de −1,20 a +0,07. Se remuestrearon emisiones completas 5.000 veces. El recuento independiente comprobó 42 combinaciones de sistema y extracción. Promediar sobre otras respuestas del mismo episodio dio 0,79 % y 0,85 %, por encima de la respuesta del video correcto. La mezcla ocasionalmente suma palabras frecuentes. Un control constante sin video llegó a 1,87 % y 99,85 % de WER, con interrogación espuria en 125 de 125 tomas sin pregunta. Los controles forzados en laboratorio no están disponibles como subtítulos de la aplicación.

| Contenido crítico de V21 | Archivo | MP4 |
|---|---:|---:|
| Frases exactas | 0/134 | 0/134 |
| Pares estrictos de negación | 0/21 | 0/21 |
| Pares estrictos de pregunta | 0/9 | 0/9 |
| Pares naturales con tema y contraste correctos | 0/12 | 0/12 |
| Cantidades numéricas correctas | 0/32 | 0/32 |
| Negaciones espurias | 33/111 | 26/111 |
| Signos interrogativos espurios | 22/125 | 16/125 |

Los 12 pares naturales reúnen 24 de las 134 tomas y se solapan con otros análisis. La única coincidencia de una negación con la palabra siguiente conservó dos palabras frecuentes y cambió el tema. Quitar los puntos de la cabeza o los del rostro produjo las mismas hipótesis en cada ruta porque V17 exige disponibilidad conjunta. Esas dos intervenciones no separan las contribuciones respectivas.

El vocabulario aprendido contiene 2.338 palabras y dos signos. Faltan 509 de las 1.998 apariciones de palabras. El mínimo teórico de WER con ese vocabulario y esos subtítulos es 25,48 %. Sólo 10/134 subtítulos son literalmente representables. La comprobación del vocabulario también dejó 17/21 pares negativos, 9/9 preguntas y 2/12 pares naturales compatibles con sus respectivas pruebas. Tampoco hubo aciertos en ellos. Una paráfrasis legítima puede recibir una penalización léxica. V16 ya enseñó que aumentar la cantidad de frases escribibles no garantiza una mejor asociación visual.

## Qué se aprende de una bienvenida correcta

El suplemento contiene tres referencias ya presentes en TRAIN y tres distintas. En las dos lecturas la primera semilla acertó exactamente una bienvenida conocida y ninguna de las tres frases nuevas. La segunda acertó dos conocidas. Ninguna de las dos tradujo el cambio de tema. La duración y la postura media no reprodujeron literalmente la bienvenida.

En un análisis exploratorio posterior, la primera semilla localizó 12 muestras de una toma de 72. Se interpoló el intervalo de 2,56 a 3,31 segundos y otro del mismo largo y energía de muñecas parecida. Se conservaron las máscaras. La primera semilla perdió la frase exacta al intervenir el intervalo propuesto y la mantuvo en el control. En la segunda semilla aumentó la pérdida en las dos lecturas en 0,194 y 0,206 nats por símbolo, frente a 0,007 y 0,008 en el control. La segunda semilla mantuvo la frase exacta en ambos casos. Falló la condición de cambio de texto replicado. Sólo hay sensibilidad de la probabilidad de una oración conocida.

## Cambio del bucle tras la refutación

La prueba inicial dependía de un único pliegue para seleccionar. Se añadió una comprobación posterior de cinco pliegues por grupo, aplicada antes del reajuste en el nuevo modo `guarded`. Se generan frases para cada toma desde una red que dejó fuera su grupo. Se reutiliza el primer pliegue y se ajustan otros cuatro modelos. Este ensayo se diseñó después de observar el fallo en DEV. Su valor predictivo queda por comprobar fuera de este banco.

| Panel interno agrupado | Tomas | F1 contenido | WER | Exactas |
|---|---:|---:|---:|---:|
| Referencia repetida en su ajuste | 8 | 54,12 % | 71,74 % | 2 |
| Referencia nueva para su ajuste | 560 | 3,02 % | 118,19 % | 0 |
| Sólo duración, mismas nuevas | 560 | 1,35 % | 102,03 % | 0 |
| Mezcla, mismas nuevas | 560 | 2,47 % | 151,95 % | 0 |

Las dos frases exactas corresponden a la misma presentación personal. Ninguna de las cinco bienvenidas completas ni de las dos presentaciones que agregaban un tema se reprodujo exactamente. El control estático acertó una frase repetida. En los 560 casos nuevos, la F1 superó a duración en cinco pliegues y a mezcla en cuatro, pero el error de palabras fue peor que duración en los cinco. Hubo 0/94 pares estrictos de negación y 0/49 de pregunta. El filtro exige al menos cuatro pliegues favorables y aciertos de ambos ejes. El candidato obtuvo cero pliegues favorables y se corta el ciclo antes del reajuste. Los 568 casos son internos y no se suman a DEV.

## Reproducción y límite de la conclusión

Se repitió el entrenamiento y la evaluación inicial completa. Coincidieron selección, pesos, predicciones y dictamen. La puntuación funciona sobre salidas selladas. Se probaron dos tamaños de lote en orden inverso. Se volvieron a rastrear los seis videos adicionales y se repitió la interfaz desde cinco MP4 originales. En tres del panel principal el rastreo de todos los cuadros alteró dos respuestas respecto de rastrear a 16 Hz. La interfaz ahora usa la cadencia de cada panel. Al igualarla reprodujo las cinco hipótesis. No se corrigió ninguna predicción del experimento con esa comprobación.

La próxima comparación debe recuperar una relación léxica completa en dos tomas reales de tema emparejado, conservarla en otra ejecución del mismo significado y perder sólo la relación pertinente al intervenir una ventana. Hay que reservar una nueva emisión antes de elegir parámetros y medir la cobertura de símbolos por pliegue. La detección automática de límites en vivo y la traducción inversa siguen pendientes.
