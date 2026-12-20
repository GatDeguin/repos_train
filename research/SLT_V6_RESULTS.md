# SLT-LSA V6 · ¿Aporta GNM a la traducción continua?

**No se demostró una ventaja de GNM en traducción a español.** En los 104 clips nuevos de prueba, incorporar GNM subió el F1 léxico sin frecuentes de 2,12 % a 2,18 %. Intercambiar únicamente el canal de GNM por el de otro mensaje lo subió a 2,34 %. La variante con GNM obtuvo peor F1 de negación que la variante de movimiento dirigido. Ninguna de las tres logró el contraste estricto en un solo par de prueba. Se mantiene la abstención por defecto.

## Alcance y datos

El [protocolo](SLT_V6_PROTOCOL.md) se registró antes del ajuste. Se usaron los MP4 originales de LSA-T en la revisión fijada de GloSL y sus poses sincronizadas. Se verificaron los relojes y la separación entre particiones mediante claves, grabaciones y huellas de los archivos disponibles. Las poses de los 360 ejemplos de ajuste coinciden con las de entrenamiento de V5. El nuevo ajuste se hizo sobre ese subconjunto para que todas las variantes dispusieran de las mismas imágenes. Cada modelo se inicializó con units5, entrenado en 6.744 clips. Los 360 clips ya formaban parte de esos 6.744.

| Panel | Clips | Grabaciones | Negación | Pregunta | Comparadores sin marca | Recortes válidos para GNM |
|---|---:|---:|---:|---:|---:|---:|
| Ajuste | 360 | 45 | 90 | 90 | 180 | 11.175 / 11.678 |
| Desarrollo | 96 | 7 | 24 | 24 | 48 | 3.755 / 3.797 |
| Prueba | 104 | 3 | 32 | 20 | 52 | 5.368 / 5.537 |

Cada par procede de la misma grabación. La diferencia mediana de duración fue 0,033 s en los tres paneles. Cuatro clips de ajuste carecían de recorte facial en todos los instantes. Se mantuvieron con el canal adicional en cero. El porcentaje de recortes disponibles mide la cobertura del detector y no su precisión. No se conoce la independencia por señante. En prueba hay 92 clips de una grabación, 10 de otra y 2 de una tercera. Se excluyeron los ejemplos usados en los paneles especificados de las rondas anteriores. Las mismas grabaciones pueden haber aportado otros fragmentos a investigaciones previas.

## Qué cambia

Se aplicó [GNM Prediction](https://github.com/google/GNM/tree/90ba15b0d4ab97c32414a363463f66e8e9215b18/gnm/prediction), concretamente [GLR v4 EDGE_XXS](https://huggingface.co/google/glr-v4/tree/e7139c988ea7c1c6f0fc481fc0a5d7198f0f217a/v4_0/tflite/glr_head_small) mediante LiteRT. Se utiliza el modelo original de puntos 2D, sin el reconstructor GMR ni el ajuste de malla 3D. La caja se calcula a partir de las poses, se amplía un 20 % y se recorta en el video original a 448 × 448. Se calcula la desviación estimada a partir de la varianza de cada punto. Se resta la media temporal ponderada del clip y se reduce el peso de los desplazamientos inciertos o sin observación. El cálculo requiere el intervalo de entrada completo. La rama de cámara utiliza ventanas, sin garantía de tiempo real.

- A conserva la representación de V5. B agrega posiciones centradas y desplazamientos faciales con dirección, manteniendo separadas las cuatro muestras de 16 Hz de cada intervalo de 250 ms. C añade a B dos muestras de GNM por intervalo, con 729 puntos cada una.
- Las tres redes usan los mismos tamaños y 1.922.663 parámetros declarados, con canales adicionales desactivados según la variante. Se ajustaron por 12 épocas con tres semillas cada una. Se conservaron los extractores de imágenes y el codificador temporal de SHuBERT. El generador recibió dos nuevos símbolos. Se agregó una pérdida auxiliar de presencia de negación e interrogación y una comparación de ambos lados del par. Ningún detector inserta palabras ni signos a mano.
- Las hipótesis se guardaron antes de la puntuación de cada panel. Los valores siguientes son medias de las tres corridas por variante. El F1 de una marca utiliza los aciertos, las omisiones y las adiciones sobre todos los clips. El F1 léxico principal excluye 18 palabras frecuentes de TRAIN, entre ellas «no». Por eso se calcula también el F1 de negación sobre el texto completo.

## Comparación principal de prueba

| Variante | F1 completo | F1 sin frecuentes | WER | F1 negación | F1 pregunta |
|---|---:|---:|---:|---:|---:|
| V5 original, sin reajuste | 8,11 % | 1,87 % | 103,25 % | 20,00 % | 0 % |
| A · Base reajustada | 9,22 % | 2,05 % | 101,59 % | 49,61 % | 0 % |
| B · Movimiento con dirección | 8,91 % | 2,12 % | 101,26 % | 49,63 % | 0 % |
| C · Movimiento y GNM | 9,27 % | 2,18 % | 101,41 % | 46,83 % | 0 % |

C omitió 9 de 32 negaciones en promedio y agregó 43 en los 72 clips sin marca negativa. V5 había omitido 28 y agregado 4. La mayor frecuencia de negación del reajuste tiene un costo elevado. Los tres valores de F1 de negación de C fueron 48,00 %, 43,96 % y 48,54 %. En todas las semillas fue inferior al de B.

| Panel y variante | F1 sin frecuentes | F1 negación | Promedio de pares con negación solo en el lado correcto |
|---|---:|---:|---:|
| Desarrollo A | 1,71 % | 30,60 % | 2,33 / 24 |
| Desarrollo B | 1,65 % | 27,44 % | 1,67 / 24 |
| Desarrollo C | 1,94 % | 33,30 % | 4,33 / 24 |
| Prueba A | 2,05 % | 49,61 % | 6,33 / 32 |
| Prueba B | 2,12 % | 49,63 % | 6,33 / 32 |
| Prueba C | 2,18 % | 46,83 % | 6,67 / 32 |

En la grabación de 92 clips, el F1 sin frecuentes de A, B y C fue 2,26 %, 2,20 % y 2,38 %. En la de 10 clips fue 0,51 %, 1,82 % y 0,81 %. En la de 2 clips fue cero en las tres. No hay una ganancia estable entre grabaciones. Los porcentajes de la prueba actual no deben compararse con los del anterior panel de 120 clips.

### Atribución del resultado

| Entrada a C | Desarrollo · F1 léxico principal | Prueba · F1 léxico principal | Prueba · F1 negación |
|---|---:|---:|---:|
| Correcta | 1,94 % | 2,18 % | 46,83 % |
| Solo GNM cruzado | 1,74 % | 2,34 % | 48,83 % |
| Canal GNM anulado | 1,83 % | 2,23 % | 47,59 % |

Cruzar el video completo bajó el F1 léxico principal de C a 1,36 % en prueba. Al poner todos los canales en cero fue 0 %. El detector auxiliar de C ordenó correctamente 15,67 de 32 pares negativos y 12,33 de 20 interrogativos en promedio. Un control por duración sola, con medio punto por empate, obtuvo 18,5 y 10 respectivamente. Un puntaje auxiliar no garantiza una traducción correcta.

## Por qué faltaban las preguntas

Los 360 subtítulos de ajuste contenían 104 aperturas y 104 cierres. Incluso recibiendo el prefijo correcto, ninguna de las nueve corridas eligió alguno de los signos como primera opción en las posiciones de referencia. Se fijó un [ajuste exploratorio](SLT_V6_PUNCTUATION.md) después de observar desarrollo. Se conservaron las predicciones principales y se modificaron solo las filas de los dos símbolos en las salidas del modelo. Las palabras, el codificador y los detectores auxiliares conservaron sus pesos. La modificación de signos puede cambiar las palabras siguientes durante la generación libre.

| Prueba tras el ajuste de signos | F1 sin frecuentes | F1 negación | F1 con al menos un signo | F1 con apertura, palabra y cierre |
|---|---:|---:|---:|---:|
| A | 2,24 % | 46,69 % | 45,88 % | 5,33 % |
| B | 2,30 % | 49,97 % | 46,57 % | 23,69 % |
| C | 2,25 % | 45,53 % | 38,17 % | 19,80 % |

En C hubo 4, 1 y 3 referencias interrogativas con una pregunta delimitada en la salida, sobre las mismas 20 de cada corrida. Se agregaron 3, 3 y 5 preguntas delimitadas fuera de las referencias interrogativas. Una pregunta bien delimitada todavía puede tratar de otro tema. En desarrollo, C obtuvo 23,43 % de F1 de ambos signos y 32,34 % al quitar GNM. En prueba, el F1 léxico sin frecuentes de C subió a 2,51 % con GNM cruzado y a 2,65 % al quitarlo. La corrección de símbolos no demuestra una contribución lingüística de GNM.

## Validación reproducida y límites

En los dos experimentos, las tres variantes V6 obtuvieron cero coincidencias exactas en prueba y cero pares estrictos en desarrollo y prueba. El control estricto exige la marca correcta por lado, ausencia de marcas espurias y al menos una palabra compartida de contenido con la referencia en cada clip. Para preguntas se exige también una apertura y un cierre en torno a una palabra. Sigue siendo una aproximación débil a la conservación del significado.

Se repitieron 16 de los 200 clips desde los MP4 con seguimiento de MediaPipe recalculado. Se conservaron los 16 para comparar, incluidos dos bajo el umbral operativo de seguimiento de manos o continuidad temporal. No se suman como datos nuevos. El F1 léxico principal de C fue 0,95 % con señal correcta y 2,16 % con intercambio total. Tras ajustar los signos fue 1,84 % y 1,70 %. La interfaz de cámara se comprobó con MP4. No se utilizó una webcam física.

Se reprodujeron los textos de las 2.160 inferencias normales de cada evaluación al invertir el orden y cambiar el tamaño de lote. Este total incluye V5 y los 16 casos reprocesados. Se guardan por separado los controles, las huellas de entrada y los pesos. [Guía técnica](../tools/slt_lsa/README.md#slt-lsa-v6).

**Decisión.** No promover C ni habilitar subtítulos automáticos. Hace falta distinguir una marca presente en el subtítulo de su realización manual o no manual y de su alcance en LSA. El siguiente contraste útil requiere pares revisados por señantes de LSA que identifiquen qué se niega o qué se pregunta, con un conjunto de grabaciones y personas independiente.
