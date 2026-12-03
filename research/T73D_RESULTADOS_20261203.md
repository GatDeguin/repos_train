# SLT-LSA · T73D · Poses originales y adaptación perceptiva

**Fecha:** 3 de diciembre de 2026. **Estado científico:** experimento terminado, diagnóstico sobre el mismo FIT. Sin validación ciega, evaluación semántica ni promoción.

## Resultado principal

Se ejecutaron ocho entrenamientos nuevos con poses originales de LSA-T: cuatro variantes, dos semillas y seis épocas fijas. El adaptador reduce el error un **0,6686 %** respecto del codificador de origen congelado y un **3,4739 %** frente a persistencia. El modelo entrenado desde cero obtiene menor error en ambas semillas: su reducción es **4,4660 %** frente al adaptador y **7,7847 %** frente a persistencia.

Esto demuestra una pequeña mejora de ajuste de la representación adaptada en esta tarea concreta. **No demuestra ventaja de transferencia frente a aprender desde cero, generalización independiente, comprensión de LSA ni mejora de traducción.** El entrenamiento desde cero también tiene más parámetros ajustables, por lo que esta comparación no aísla causalmente el efecto del preentrenamiento.

Los datos numéricos completos, sin identificadores de clips, están en [T73D_FIT_RESULTS_20261203.json](T73D_FIT_RESULTS_20261203.json). El exportador reproducible es [t73_summarize_fit.py](../tools/t73_summarize_fit.py).

## Qué se ejecutó

| Elemento | Cantidad o condición |
|---|---:|
| Clips originales | 352 |
| Grabaciones | 24; no equivalen a 24 signantes independientes certificados |
| Fotogramas nativos | 118.998 |
| Bytes originales conservados | 1.038.857.600 |
| Ventanas causales de ajuste | 4.579 |
| Coordenadas observadas evaluadas | 1.066.086 en total, sumando tres horizontes |
| Variantes y semillas | 4 × 2 = 8 modelos |
| Presupuesto | 6 épocas por modelo, última época fija |
| Tiempo del proceso completo de entrenamiento | 27,084 segundos en CPU; incluye preparación y evaluación |
| Relectura sin red | 352 aciertos de caché, 0 solicitudes |
| Pruebas de ingeniería | 107 de herramientas y 7 existentes; todas satisfactorias |

Los originales preservan cuerpo, manos, cara, confianza, máscaras y reloj de origen. El decodificador recupera 75 puntos de cuerpo/manos y 468 faciales; no inventa los diez puntos adicionales de un esquema de 553 puntos. Este entrenador transforma las manos a 42 puntos 2D normalizados con apoyo de hombros y muñecas. **No usa la cara ni subtítulos como entrada o objetivo.** Preservar información en los archivos no significa que el modelo ya la esté utilizando.

El conjunto es exactamente el FIT histórico de T69, fijado antes de adquirir las poses o entrenar. Se usa solo geometría del TRAIN oficial; no se leyó geometría de CAL, DEV ni TEST de esta línea experimental. Los modelos de origen son los dos T68-P cross verificables, entrenados en LSA64 con participantes 1–4. Se cargaron únicamente sus capas de codificación y se inicializaron cabezas nuevas. El archivo privado de pesos de la adaptación dispersa más reciente no se recuperó; no se presenta como padre de este experimento.

## Métrica y comparación

Se predice el desplazamiento futuro de las manos en coordenadas normalizadas. La tabla muestra MAE ponderado por coordenadas observadas y, para los modelos aprendidos, el promedio aritmético de las dos semillas. **Menor es mejor. No es una tasa de acierto ni una distancia en centímetros.**

| Variante | Parámetros entrenables | MAE agregado | Reducción frente a persistencia |
|---|---:|---:|---:|
| Persistencia: desplazamiento cero | 0 | 0,097383983 | Referencia |
| Codificador de origen congelado + cabeza nueva | 12.348 | 0,094633733 | 2,8241 % |
| Codificador congelado + adaptador + cabeza nueva | 13.948 | 0,094000979 | 3,4739 % |
| Codificador y cabeza desde cero | 42.636 | 0,089802934 | 7,7847 % |
| Control de máscaras, sin geometría | 42.636 | 0,097486185 | −0,1049 % |
| Velocidad constante, referencia descriptiva adicional | 0 | 0,173698844 | −78,3649 % |

| Variante | Semilla 681203 | Semilla 681204 |
|---|---:|---:|
| Congelado | 0,094744927 | 0,094522538 |
| Adaptador | 0,094068245 | 0,093933713 |
| Desde cero | 0,090345809 | 0,089260059 |
| Solo máscaras | 0,097508548 | 0,097463822 |

Los tres horizontes son una, dos y cuatro observaciones posteriores al ancla en la secuencia muestreada. El muestreo usa el último fotograma disponible, conserva los tiempos nativos y elimina índices repetidos. Por ello los intervalos reales son aproximadamente **33,37–66,73 ms**, **100,00–133,47 ms** y **233,33–266,93 ms**; no deben anunciarse como tiempos exactos de 62,5/125/250 ms.

| Variante | MAE horizonte 1 | MAE horizonte 2 | MAE horizonte 4 |
|---|---:|---:|---:|
| Persistencia | 0,056023697 | 0,093152184 | 0,143324033 |
| Congelado, media | 0,055462933 | 0,091324849 | 0,137439809 |
| Adaptador, media | 0,055024374 | 0,090638703 | 0,136664949 |
| Desde cero, media | 0,052299495 | 0,086180904 | 0,131242949 |
| Solo máscaras, media | 0,056138556 | 0,093225976 | 0,143442014 |
| Velocidad constante | 0,072498130 | 0,145228609 | 0,304302894 |

## Controles e integridad

Las entradas estáticas, el pasado invertido manteniendo el ancla y los patrones de visibilidad, y la geometría anulada empeoran el error de los modelos geométricos. Por ejemplo, el modelo desde cero pasa de MAE 0,089802934 con el contexto original a 0,094886153 con postura estática, 0,118407707 con pasado invertido y 0,106527236 con geometría anulada. Son intervenciones descriptivas sobre el FIT; no constituyen ejemplos lingüísticos independientes.

La referencia de velocidad constante se declaró como análisis adicional después de congelar el protocolo. No cambió el presupuesto, la selección ni los pesos. Predice a partir de las dos últimas observaciones del contexto y sus tiempos; cuando falta soporte, conserva desplazamiento cero dentro del mismo denominador. Su disponibilidad fue de aproximadamente 98,15–98,20 % de las coordenadas evaluadas. La auditoría reprodujo exactamente ventanas, targets, máscaras y persistencia del entrenador. Su error es mayor que persistencia y que los ocho modelos; vencer esta referencia, por sí solo, aporta poca evidencia sobre el uso de geometría.

Los ocho checkpoints se recargaron y reprodujeron exactamente las predicciones evaluadas, con diferencia máxima cero. Los hashes del entrenador, protocolo, agenda y pesos quedaron registrados. Las capas congeladas de origen conservaron sus valores. Las pruebas incluyen causalidad del codificador antes de la cabeza inicialmente nula, perturbación localizada del futuro, rechazo de metadata alterada, integridad del caché y separación de reservas.

De los 352 originales, 61 coinciden con checksums declarados previamente. Los otros 291 quedaron fijados por hash en su primera adquisición desde la revisión de origen especificada. Esto asegura repetición posterior de esos bytes, pero no debe describirse como 352 verificaciones contra checksums independientes anteriores.

## Corrección del historial de exposición

La reconstrucción exacta de T30/T60/T62/T63/T64/T67/T68 demuestra que la unión conservadora de reservas históricas cubre las 51 grabaciones del TRAIN oficial. Bajo esa regla global quedan **cero grabaciones y cero clips admitidos**; la cifra provisional anterior de 17 grabaciones/2.268 clips no era válida para esa política.

Ese resultado permanece en [T73_RESERVATION_AUDIT.json](T73_RESERVATION_AUDIT.json). Se verificó que su manifiesto vacío rechaza la adquisición antes de crear caché, leer poses o entrenar. T73D usa un manifiesto separado y explícito de desarrollo FIT históricamente expuesto, autorizado por la alternativa ya documentada de continuar por línea experimental. No libera las reservas globales ni convierte los datos reutilizados en validación ciega. Tampoco modifica modelos, particiones ni resultados anteriores.

## Reproducción y continuidad

El código y protocolo se publicaron antes del ajuste en el commit [d5025d53b9ee36bcaa06dd9f61b697cc8cc987f0](https://github.com/GatDeguin/repos_train/commit/d5025d53b9ee36bcaa06dd9f61b697cc8cc987f0), en la rama [lsat-t73-provenance-cache-20261203](https://github.com/GatDeguin/repos_train/tree/lsat-t73-provenance-cache-20261203). El entrenador ejecutado conserva SHA-256 `b2092f1fdc50b7559f6df51a862dc66484ee322bbf456565c296f3d149ae4697`; el manifiesto FIT, `9f08a8a236a874a0a13d9e65547aeae315ce819798767a01fd54c1a86661de72`.

El conjunto privado se divide en cuatro archivos de poses originales, con 88 clips cada uno, más un archivo de evidencia con los ocho modelos, dos padres, protocolos, resultados, procedencia, controles, pruebas e instrucciones de restauración. El código se conserva en Git; la geometría privada no se publica en el repositorio. La rama principal y el modelo desplegado no se modifican.

## Consecuencia para la siguiente etapa

Esta ejecución elimina el bloqueo de disponer de poses originales reproducibles y produce una comparación inicial honesta sobre ellas. El siguiente requisito científico es evaluar aprendizaje semántico y generalización con un protocolo independiente cuya exposición esté registrada. La adaptación actual no cumple ese requisito. Antes de atribuir un beneficio al preentrenamiento también se necesita una comparación con capacidad y presupuesto suficientemente controlados; repetir épocas hasta mejorar este FIT no sustituye esa evidencia.
