# T47 — LSA64 completo, base recuperada y cierre de resultados

## Resultado y decisión

Se completó la extracción real de LSA64: **3.200/3.200 archivos de coordenadas y máscaras**, con 320 muestras por señante y 50 por clase. Se recuperaron los paquetes exactos de V6.2 y del candidato RGB original. Se cerró T46B con resultado semántico negativo y se auditó la mejora geométrica de T43-C-N. **No se demostró una mejora robusta de traducción y no se promovió ninguna versión.**

V6.2 permanece como base estable confirmada por el usuario en Windows UTF-8/Python 3.14. Su paquete, sus 54 archivos verificados y los pesos del candidato permanecieron intactos. La inferencia local de esta ejecución usó Linux/Python 3.12.16; la extracción aislada usó Linux/Python 3.13.18. No son pruebas nuevas del equipo Windows del usuario.

## 1. Extracción completa y conservación privada

Los 256 IDs ausentes del respaldo T44 ya habían sido utilizados: señantes 1/4, repetición 1, en entrenamiento RGB histórico; señantes 7/8, repetición 1, en desarrollo histórico. No son muestras nuevas ni señantes nuevos. El artefacto original de 256 había expirado; sus recibos conservaban los hashes de cada video. Los 18 lotes posteriores sumaban exactamente 2.944 IDs, sin esos 256.

La [ejecución 47023978525](https://github.com/GatDeguin/repos_train/actions/runs/47023978525), job `143972272904`, productor `8be34fcf3b6c6af326ab7c6480c8980d57ccbf95`, reextrajo únicamente ese conjunto mediante el extractor V6.2 original. Verificó el ZIP RGB oficial, los 256 hashes de video, el código del extractor y ambos modelos MediaPipe antes de admitir resultados. Las coordenadas se transfirieron cifradas y se conservaron en un respaldo privado; no se publicaron videos, coordenadas sin cifrar ni claves privadas.

| Resultado de la nueva extracción | Medido |
|---|---:|
| Solicitados/admitidos | 256/256 |
| Errores | 0 |
| FIT histórico / DEV histórico | 128 / 128 |
| Frames muestreados | 7.961 |
| Clips sin detección de manos | 9 |
| Recuentos de frames iguales al recibo antiguo | 256/256 |
| Recuentos de frames con manos iguales | 244/256 |
| Tiempo del proceso de extracción | 227,53 s |
| Mediana / P95 por clip | 1,664 / 2,271 s |

El tiempo incluye extracción por lotes con dos procesos y carga de modelos por clip; excluye instalación y descarga del corpus. No mide latencia de cámara ni traducción. Pico RSS del proceso principal: 149.152 KiB; máximo registrado para procesos hijos: 1.112.664 KiB. El último no es una medición simultánea de memoria total del conjunto de procesos.

La unión verificó los 2.944 hashes previos y los 256 NPZ nuevos, preservó sus bytes exactos y comprobó la cuadrícula 64 clases × 10 señantes × 5 repeticiones. Los archivos de TEST9/10 se copiaron y verificaron como bytes opacos, sin cargar sus arrays ni ejecutar clasificadores.

**Respaldo completo:** `LSA64_V62_RGB_3200_privado.zip`, 32.684.750 bytes, SHA-256 `27cb2e8033f61816a41f110967808b1418a594516895e60932b0e6bafd7dc3b2`. Contiene 3.200 NPZ, 19 manifiestos, inventario y manifiesto de hashes. Los 3.220 archivos de contenido se verificaron después de crear el ZIP. La escritura persistente del respaldo privado fue confirmada.

Diagnóstico completo según manifiestos: 103.099 frames muestreados, 82.110 con alguna mano, **86 clips sin ningún frame de manos**. La disponibilidad de 3.200 extracciones no significa 3.200 ejemplos visualmente utilizables ni exactitud semántica.

### Variación respecto de la extracción antigua

En los 256 recuperados, dos clips ganaron un frame de manos cada uno y diez perdieron veinte en total: 6.257 → 6.239, diferencia neta −18. Los nueve IDs sin manos son exactamente los mismos. La fuente y el número de frames coinciden; no se dispone de los NPZ antiguos para verificar igualdad geométrica. El runtime histórico utilizó OpenCV 4.11 y el nuevo 4.13. No se atribuye causalmente la diferencia a esa versión, ni se interpreta el recuento como precisión del detector.

## 2. Base estable y candidato RGB recuperados

| Paquete | Bytes | SHA-256 |
|---|---:|---|
| LSA64_V6_2_Windows_UTF8.zip | 39.231.277 | `e0ff0ff1412ad8b72e3a3ab911ea6e5fedf8f7633c71b746345470b929bff2e3` |
| LSA64_V6_2_experimento_RGB_128.zip | 14.147.718 | `d1f3f63f24da32b8c8a888b5bc7925c372a5ff49c7309fe29ff78b945bab5f04` |

V6.2 pasó 54/54 hashes internos al recuperar y al cerrar el trabajo. El candidato `candidate.npz` conserva SHA-256 `afb5bece3daa1b20ce093af8862b227b8eba67e7da1fd91d59f0af3bac1e8045`. No se tocaron los pesos ni la selección histórica. El paquete estable original queda disponible para rollback.

## 3. Comparación RGB efectivamente ejecutada

Se fijó antes de inferir un único panel histórico: señantes 7–8, repetición 2, 128 clips. Su ZIP SHA-256 `eae839931cd720b9559949a2531b35dda30e6e91e65fd877a7b30440df9e2501` coincide con el panel `new_dev` del experimento original. No es la evaluación histórica de 128 clips de otros señantes, ni una reserva ciega nueva. No hubo entrenamiento, recalibración ni selección.

| Modelo ejecutado localmente | Top-1 | Top-3 | Top-5 | Emisiones | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Componente SVM de V6.2 | 95/128 | 113/128 | 114/128 | 119/128 | 73,75% |
| Componente SVM del candidato RGB | 104/128 | 113/128 | 114/128 | 119/128 | 82,66% |
| T45 relaciones completo | 109/128 | 114/128 | 117/128 | 121/128 | 85,36% |
| T45 relaciones prefijos | 109/128 | 115/128 | 117/128 | 121/128 | 85,73% |

Los dos SVM son componentes, no las fusiones completas. **Referencias históricas recuperadas sobre exactamente ese panel:** V6.2 completo 107/128 y candidato fusionado 111/128; no se reinfirieron ahora porque requieren Torch, ausente del entorno local. Las métricas nuevas de T45 no superan ese mejor resultado histórico. T45 y los modelos antiguos tienen distintas historias de entrenamiento, por lo que la tabla no aísla una comparación causal de arquitecturas.

La integridad geométrica previamente congelada en T46 bloqueó las 121 emisiones de cada T45 sobre geometría nula, manteniendo las decisiones de los 128 clips originales y de todos los otros controles. Es admisión de clips completos, no una nueva prueba del emisor a reloj fijo. T45 prefijos todavía conserva 77/128 aciertos con frames desordenados y 94/128 al conservar máscaras y desordenar geometría; estático 46/128, invertido 42/128. No permite atribuir el reconocimiento robustamente al orden temporal.

Se conservaron rankings por ID, Top-1/3/5, F1, cobertura, abstenciones, precisión condicional, métricas por clase y señante, siete condiciones y tiempos. Mediana/P95 de características y clasificador: SVM estable 17,959/18,903 ms; SVM RGB 18,512/19,373 ms; T45 completo 0,446/0,543 ms; T45 prefijos 0,430/0,528 ms. Excluyen RGB, MediaPipe, cámara y traducción. Auditoría aritmética independiente: **2.077 comprobaciones aprobadas**, sin una segunda extracción o inferencia.

## 4. Traducción natural: T46B cerrado sin mejora robusta

[Cierre T46B verificado](https://github.com/GatDeguin/repos_train/blob/7c0486bc20789c10bc0f36420050aeaf19e7c25b/research/T46B_FROZEN_RESIDUAL_RESULT.md). Se recuperó el run ya completado, no se volvió a entrenar. Tres brazos, 1.023 FIT, 144 CAL y 238 DEV histórico; selección por CAL antes de adquirir DEV.

| Generación libre sobre 238 clips | WER | chrF++ | CER | Salidas distintas |
|---|---:|---:|---:|---:|
| T42 visual recargado | 99,3659% | 1,98724 | 93,3940% | 2 |
| T46 visual CE | 99,6416% | 2,54019 | 91,7831% | 6 |
| T46 visual contraste | 99,8897% | 2,20771 | 92,3634% | 1 |
| T46 sin geometría, contraste | 99,8897% | 2,20771 | 92,3634% | 1 |

Todas las variantes obtienen cero coincidencias exactas. BLEU4 de CE es 0,01660; los otros tres de la tabla, cero. CE mejora ligeramente chrF++/CER pero empeora WER frente a T42 visual; sus controles visuales no se ejecutaron. Contraste tiene agregados iguales al prior lingüístico en original/cero/estático/desordenado/invertido. Eso no prueba identidad literal sin hashes de hipótesis, que no se exportaron.

Se conservó el log y se aprobaron 34 comprobaciones de fuentes, selección y agregados. No se pueden recalcular independientemente las métricas textuales ni auditar errores factuales sin hipótesis y referencias por clip. Los nuevos pesos T46B **no se persistieron** en el productor; sus hashes registrados no equivalen a checkpoints recuperables. El parent T42 sí se recuperó y respaldó con sus cuatro pesos y 13/13 hashes internos.

## 5. Mejora geométrica de T43-C-N verificada

La ejecución externa ya activa [47021826248](https://github.com/GatDeguin/repos_train/actions/runs/47021826248) completó nueve entrenamientos: tres semillas × relaciones/raw/nuisance. Se recuperaron sus pesos y se auditaron **20/20 hashes y 338 comprobaciones**. Cada modelo tiene 112.424 parámetros, comprobados en las cabeceras de sus archivos. La selección se hizo con CAL; no se eligió una semilla por DEV.

En 826 ventanas de 220 clips y siete grabaciones históricas, el MAE medio de relaciones fue **0,222435**, frente a **0,261241** raw de igual capacidad, **0,362059** nuisance entrenado y **0,371618** persistencia. Reducción de error: **14,85%**, **38,56%** y **40,14%**, respectivamente. La ventaja frente a raw y nuisance aparece en las tres semillas y las siete grabaciones para cada semilla; no son 21 unidades independientes.

El intervalo descriptivo de la ganancia MAE macro frente a raw fue [0,030577; 0,050778], bootstrap de 50.000 remuestreos pareados por grabación. Son siete clusters históricos; no confirma generalización a personas nuevas. El control estático da MAE 0,393555, el retardado 0,366595 y el de geometría cero 0,534118.

Este modelo reconstruye dedos artificialmente ocultados donde el extractor los observaba, exige muñeca visible y conoce la duración del hueco. No es un traductor ni una prueba de oclusión física. Se conserva como candidato de componente visual con las tres semillas y los comparadores. Los nueve pesos fueron recuperados, verificados y respaldados fuera de la retención temporal de Actions.

## 6. Estado y siguiente intervención

Los heads observados de main siguen siendo `0f28c0ed9c9950a843aba86506b3fa9c7ea7a520` en repos_train y `7be832659f0e9fe8241eb49c83bda5d8c32091e9` en SLT_v2. Todo lo nuevo quedó en ramas aisladas. El nuevo run T47 usó un runner público estándar y no subió artefactos ni cachés de Actions; no se contrataron servicios externos.

La hipótesis siguiente cambia: comprobar si la representación aprendida de relaciones que mejora la reconstrucción aporta señal visual-semántica por encima de duración/máscaras y del prior de texto. Primero debe superar una prueba FIT pequeña de aprendizaje y dependencia de la fuente; después, selección en CAL y evaluación de grabaciones reservadas antes de seleccionar, con historial de exposición verificado. Las imputaciones deben conservar máscara observada e incertidumbre separadas. No se asume seña = palabra y no se presume que esa intervención tendrá éxito.

Siguen pendientes la mejora semántica robusta, integración y aprendizaje de LSA-T completo, controles factuales de negación/número/referentes/omisiones/alucinaciones, BERTScore realmente disponible, segmentación continua, calibración de abstención sobre habla signada continua y latencia de extremo a extremo con cámara física. No se simuló cámara ni se declaró cumplida la meta de traducción.
