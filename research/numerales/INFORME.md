# ¿Cuándo conserva el número un sistema de LSA a español?

**Decisión del 5 de diciembre de 2026.** Mantener V6.2 como versión estable. En esta ejecución se recuperó el seguimiento de la persona correcta en un pasaje de LSA y se corrigieron diferencias de número que el objetivo de entrenamiento descartaba. Ningún candidato demostró una mejora robusta de traducción continua. En particular, un reconocedor de numerales que acertó seis de diez también inventó números ante palabras como *tomate* y *manzana*.

## Punto de partida

El registro T102 ya documentaba la extracción de 3.200 poses de LSA64. Esta ejecución recuperó y ejecutó el estable y el candidato RGB en nuevas comparaciones de reconocimiento. Sus referencias históricas son 218/256 y 227/256 en validación, y 100/128 y 107/128 en la evaluación ampliada. La auditoría anterior de frases documentaba 0/29 pares resueltos recíprocamente por T116 y 0/8 hechos conservados en una obra externa por los dos decodificadores T52. Esos datos se usaron como antecedentes. [Registro acumulado previo](https://github.com/GatDeguin/repos_train/blob/3aea61f61814778d89ca89651020d4546faaaa6c/research/fidelidad/INFORME.md) · [Extracción T102](https://github.com/GatDeguin/repos_train/blob/ca71366c8bce4d9fd5511255d7df911252e82336/research/T102_EVIDENCIA_20261204.json)

## Cardinales aislados

Diez valores del uno al diez. Una toma por valor de Sueñaletras Argentina para aprender los prototipos y otra de HandUp para desarrollo. Sueñaletras ofrece por separado lectura labial y seña; se usó únicamente el archivo de la seña. En HandUp las entradas numéricas muestran varias vistas de la misma demostración. Se puntuó el plano completo y se replicó además el resultado del prototipo con el recorte frontal definido antes de puntuar. Las tomas difieren entre fuentes. La identidad entre señantes queda sin certificar. [CEDETi UC](https://www.cedeti.cl/recursos-gratuitos/tecnologias-inclusivas/suenaletras/) · [HandUp, revisión fijada](https://github.com/Avril2304/HandUp/commit/f6baaae16df94e8a58b0efeef378de09ac221ce3) · [Protocolo congelado](https://github.com/GatDeguin/repos_train/tree/1480f034bdb638b61801d806d65a68be0885462d/research/numerales)

| Modelo o control, diez clips | Top-1 | Top-3 | Top-5 | Macro-F1 | Emitidos | Correctos entre emitidos |
|---|---:|---:|---:|---:|---:|---:|
| Prototipo de postura, imagen completa | 1 | 4 | 9 | 0,020 | 10 | 1/10 |
| Prototipo de secuencia DTW, imagen completa | 3 | 5 | 8 | 0,179 | 10 | 3/10 |
| Mismo prototipo, plano frontal | 3 | 7 | 9 | 0,179 | 10 | 3/10 |
| SIGNALIS externo congelado | 6 | 7 | 8 | 0,533 | 8 | 6/8 |
| T52 511203, elección entre diez | 1 | 3 | 5 | 0,025 | 10 | 1/10 |
| T52 511204, elección entre diez | 0 | 3 | 5 | 0,000 | 10 | 0/10 |

En imagen completa DTW obtuvo 7/10 con el cuadro central repetido, 2/10 barajado y 3/10 invertido. Se abstuvo en todos los vacíos y en todos los controles que conservaron sólo la máscara. La referencia de duración y visibilidad acertó 1/10. Para SIGNALIS, los Top-1 fueron 6/10 estático, 0/10 barajado y 6/10 invertido. En vacío o sólo máscara se abstuvo 10/10. Para números aislados una configuración estática puede contener información real. Estos resultados impiden atribuir una ventaja al orden temporal en este banco. La incertidumbre es amplia con una única toma por valor. [Controles y desglose por valor](full.json) · [Plano frontal](front.json) · [Referencia numérica externa](referencias_numericas/README.md)

En 14 clips monovista con otras etiquetas, SIGNALIS emitió un número en cuatro. Tres seguían mostrando un número al final del clip. Entre las cuatro tomas que tampoco coincidían con LSA64 hubo dos emisiones, *manzana* como 4 y *tomate* como 5. Es una prueba de falsos positivos con entradas de diccionario. La tasa por hora de cámara y la precisión con la prevalencia natural siguen pendientes. En los diez positivos la primera emisión tardó una mediana de 2,386 s entre quienes obtuvieron alguna. El extractor procesó 579 cuadros en 13,59 s de tiempo transcurrido en un equipo con CPU, incluida la inicialización por archivo. El motor JavaScript sumó 25,43 ms. [Controles con palabras de otro significado](referencias_numericas/resultado.json) · [Tiempos y entorno](referencias_numericas/medicion.json)

Los dos T52 en generación libre emitieron texto en los diez casos y omitieron los diez valores. Para 511203 y 511204, respectivamente, chrF++ fue 6,84 y 5,54, BLEU 0 y 0, WER 320 % y 400 %, CER 400 % y 520,93 %, BERTScore F1 0,6690 y 0,6694. Los errores de inserción pueden llevar WER y CER por encima de 100 %. El valor numérico comprobado sigue siendo la medida de fidelidad directamente interpretable aquí. El material no ofrece referencias independientes para puntuar negación, referentes u omisión de proposiciones completas en estos diez ejemplos. [Generación y errores](baselines/results/t52_generacion_numerales.json) · [BERTScore](baselines/results/t52_bertscore_numerales.json)

## Transferencia entre entradas de diccionario

Se asignaron por concepto 20 pares a aprender una distancia visual, 16 a desarrollo y 30 a reserva. Se apartaron antes de puntuar seis mosaicos multivista, cuatro del ajuste y dos del desarrollo. Faltó geometría utilizable en una toma de ajuste. La distancia aprendió de 15 coincidencias y 225 emparejamientos de conceptos distintos. Se evaluó con una plantilla de la fuente A por alternativa y una consulta de la fuente B. Los 14 conceptos de desarrollo eran distintos a los usados para aprender la distancia.

| Desarrollo, 14 conceptos | Top-1/3/5 | Macro-F1 | Cobertura |
|---|---:|---:|---:|
| Distancia aprendida con tres ventanas | 4 / 7 / 7 | 0,219 | 14/14 |
| DTW inicial | 4 / 8 / 8 | 0,179 | 14/14 |
| T52 511203 con las mismas alternativas | 1 / 2 / 4 | 0,010 | 14/14 |
| T52 511204 con las mismas alternativas | 1 / 2 / 5 | 0,029 | 14/14 |

La nueva distancia identificó *pan* y perdió *manzana*. Barajar o invertir conservó 4/14. La máscara o el vacío produjeron 14 abstenciones. La duración y visibilidad solas acertaron 1/14. La mejora exigida era de tres aciertos adicionales en desarrollo. Los 30 conceptos de reserva conservaron sus videos cerrados. [Selección congelada previa](https://github.com/GatDeguin/repos_train/tree/d635ff575226e35bc0bf8a1b83712e7f6d78a812/research/numerales) · [Resultados por clase](lex_dev.json)

El cotejo por SHA-256 del contenido completo identificó **18 copias exactas de LSA64 CUT** entre las 36 tomas HandUp examinadas, ocho del ajuste y diez del desarrollo. Todas corresponden al ID histórico de señante 001 y repetición 001. Esos diez ejemplos estaban en el panel histórico de ajuste de RGB. En el estrato monovista sin coincidencias con LSA64, cada método acertó 1/4. El denominador no permite una conclusión por persona. [Identidades de archivo](procedencia/sha256_cut_matches.json) · [Procedencia y límites](procedencia/README.md)

V6.2 y el candidato RGB acertaron 7/10 en las copias de ajuste de HandUp y 1/10 en las tomas Sueñaletras de los mismos conceptos. En estas últimas, Top-3/5 fue 1/1 para V6.2 y 3/4 para RGB. Ambos obtuvieron 4/10 en el control estático y emitieron una etiqueta incorrecta en los cuatro conceptos adicionales fuera de vocabulario. Estas mediciones explican por qué una mejor cifra en el archivo histórico no basta para el uso en cámara. [Comparadores congelados y rollback](baselines/README.md)

## Número gramatical dentro de frases continuas

Se localizaron cuatro ejemplos de plural que Moretti, Sapei y Ferreyra glosaron en una misma emisión de CN Sordos. La correspondencia con los clips de LSA-T se comprobó por imágenes del artículo y 1.239 fotogramas RGB. Los cuatro anclajes recibieron 155, 171, 112 y 83 coincidencias geométricas consistentes. Dos caen a 0,10 y 0,17 s del final redondeado. La atribución lingüística corresponde al pasaje citado y tres referentes. La grabación tuvo exposición en la validación histórica de T116, aunque estos cuatro IDs concretos no formaron parte de su ajuste o validación históricos. [Artículo](https://doi.org/10.5281/zenodo.7956672) · [Anclajes, intervalos y diagnóstico](plural/LEEME.md)

T116 prefirió la alternativa singular en los cuatro pasajes, incluso al variar los bordes. En un caso, la pose seguía a la persona acompañante. Se reextrajo la persona que señaba sobre los mismos 150 cuadros, con una mano visible en 150/150 y ambas en 130/150. El margen plural menos singular pasó de −2,068 a −2,105. En los otros tres pasajes la pose correspondía a la persona que señaba en el fotograma verificado. Cuatro positivos de una misma emisión no permiten estimar sensibilidad y especificidad poblacionales. [Corrección del seguimiento](plural/correccion.json)

Se implementó un objetivo español reversible que distingue las formas literales. Sin artículos, el objetivo T116 distinguía 1/7 pares singular/plural del artículo y el nuevo distingue 7/7. Para los diez numerales hay 45 pares distintos. T116 distinguía 0/45 y el nuevo 45/45, tanto en cifras como en letras. La prueba comprueba que la representación conserva la diferencia escrita. La variante no asigna por sí sola ese significado a una mano o trayectoria. [Implementación](plural/objetivo_literal.py) · [Contrastes de texto](plural/objetivo_resultados.json)

## Aprendizaje visual de concordancia sin reutilizar la evaluación histórica

Desde el TRAIN oficial del catálogo se apartaron las grabaciones de la validación histórica T116 y de los cuatro pasajes. Se formaron pares con una forma singular y una plural de la misma base española. La etiqueta procede del subtítulo y puede referirse a otra parte del clip. Se fijaron por grabación 48 pares de entrenamiento, 16 de desarrollo y 9 de reserva. La admisión primaria de pose dejó 37 pares de 23 grabaciones para entrenar y 12 pares de 9 grabaciones para evaluar. Los nueve pares reservados pertenecen a ocho grabaciones. No se abrieron sus poses ni el test oficial. [Protocolo, banco y código congelados](https://github.com/GatDeguin/repos_train/tree/84223c8967886725b13323cc5af555578cc08a75/research/numerales/concordancia)

| Modelo | Pares con el plural mejor puntuado | Aciertos individuales | Macro-F1 individual |
|---|---:|---:|---:|
| Movimiento y cambios de dirección aprendidos | 4/12 | 8/24 | 0,329 |
| Postura aprendida | 8/12 | 17/24 | 0,704 |
| Duración y visibilidad | 4/12 | 11/24 | 0,457 |
| T116, con los dos sintagmas candidatos disponibles | 6/12 | 13/24 | 0,467 |

La sonda de movimiento subió a 7/12 al barajar. En estático empató los 12 pares. Sin geometría se abstuvo en 24/24 clips. La postura puntuó 8/12 incluso en estático. Top-3 y Top-5 no son informativos con dos alternativas. La unidad de generalización es la grabación. La prueba tampoco identifica por sí sola si la persona señaló plural. Una segunda ejecución reprodujo los resultados y los hashes de los tres modelos pequeños. Un archivo TRAIN válido de 12.976.709 bytes excedía el límite de lectura histórico de 12 MB; se recuperó completo. La sensibilidad posterior incorporó el par 38 al ajuste y volvió a dar 4/12 para movimiento en el mismo desarrollo. [Resultados y controles](concordancia/resultado.json) · [Sensibilidad](concordancia/sensibilidad_fit.json) · [Receta](REPRODUCIR.md)

## Decisión

El siguiente experimento debe medir una diferencia semántica visible en el propio intervalo de LSA. Hay siete pares singular/plural identificados por la fuente lingüística; faltan videos completos accesibles para obtener suficientes ejemplos contrastados en ambos sentidos. Las cuatro ventanas de CN Sordos pueden servir para comprobar localización. Se reservó por metadatos el par editorial *nene/nenes* y se preserva para después de seleccionar con otras tomas. El criterio de avance es recuperar ambas direcciones del contraste en sustantivos y grabaciones apartados, con identificación de la persona activa, y luego conservar la cantidad en español libre. Sólo entonces tendría sentido probar emisión continua y latencia en cámara física. [Mapa de los pares](plural/pares_fuente.csv) · [Reserva editorial](plural/nene_reservado.json)
