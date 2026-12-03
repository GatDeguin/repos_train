# T47 — Auditoría del componente visual T43-C-N

## Decisión

**Retener T43-C-N como candidato de reconstrucción geométrica. No promoverlo como traductor.** Al recuperar una ejecución externa que ya estaba iniciada, verificamos una reducción del error frente a coordenadas raw y frente a un nuisance entrenado, consistente en tres semillas y siete grabaciones históricas. Este cierre agrega auditoría y respaldo; no representa un nuevo entrenamiento realizado por T47.

La mejora es de reconstrucción de articulaciones artificialmente ocultadas en poses de LSA real. No demuestra traducción más fiel, reconocimiento semántico, oclusiones físicas difíciles ni generalización a señantes nuevos. V6.2 no se modifica.

## Procedencia y reproducción

| Elemento | Identificador |
|---|---|
| Productor | `86f6172fda76979bc0afcfa50a05882bb1a8b2bd` |
| Rama experimental | `lsat-t43c-causal-original-poses` |
| Ejecución completada | [47021826248](https://github.com/GatDeguin/repos_train/actions/runs/47021826248) |
| Job | `143965162101` |
| Código fijado | [tools/t43c_native.py](https://github.com/GatDeguin/repos_train/blob/86f6172fda76979bc0afcfa50a05882bb1a8b2bd/tools/t43c_native.py) |
| Workflow fijado | [.github/workflows/t43c-native.yml](https://github.com/GatDeguin/repos_train/blob/86f6172fda76979bc0afcfa50a05882bb1a8b2bd/.github/workflows/t43c-native.yml) |
| Artefacto de resultados y nueve pesos | `t43c-native-audit`, ID `15679033420` |
| Tamaño del ZIP | 4.738.510 bytes |
| SHA-256 ZIP | `b9846e455ec96b2ff3babdcb309dbbf6058f1a9e91d5589c784fe1dfc3926f4c` |
| Fuente GloSL fijada | `2d50746aac2d6640a5d955e26264424b93401a28` |
| SHA-256 de anotaciones | `4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb` |
| SHA-256 del congelamiento parental T42 | `fb794d28c8b06a6526cc4c69ed9140291a09d773aae444ef2b491518e7d63621` |

La ejecución terminó con éxito el 2026-12-03 aproximadamente a las 02:50 UTC (2026-12-02, 23:50 de Buenos Aires). El paso de subida de artefactos también terminó con éxito. GitHub declara expiración del artefacto el 2026-12-06 a las 02:50:10 UTC; no se debe tratar ese almacenamiento temporal como conservación permanente.

El respaldo de auditoría incluye un snapshot exacto de ocho módulos propios y el workflow, con rutas, URLs fijadas, SHA-256, tamaños y hashes Git de cada blob. Los nueve hashes Git fueron verificados; no se exportan videos, poses ni captions del corpus.

También se conservaron byte por byte los seis JSON parentales que consume T43-C-N, obtenidos del artefacto T42 ID `15675570594`: manifiesto, congelamiento, protocolo y recibos FIT/CAL/DEV. Su ZIP original de 24.618.647 bytes tiene SHA-256 `4e88be99f781153d0de8f6fab40ffbd588d94769b1c22941b93f6f73d961bfd2`; se verificaron 13/13 hashes internos. El respaldo completo T42 se conserva por separado, sin duplicar sus pesos en el snapshot de T43-C-N.

## Protocolo y denominadores

Se reutilizó la cohorte histórica T42 de **1.023 FIT, 144 CAL y 238 DEV**, con separación por grabación. La adquisición de DEV se hace después de congelar todos los checkpoints. **TEST no fue adquirido.**

Después de requerir ventanas con el dedo objetivo observado y muñeca visible:

| Partición | Ventanas | Clips con alguna ventana |
|---|---:|---:|
| FIT | 3.182 | 878 |
| CAL | 533 | 132 |
| DEV histórico | 826 | 220 |

DEV contiene siete grabaciones; su número no acredita siete personas distintas. No es una reserva ciega nueva.

Cada ventana contiene 24 observaciones aproximadamente a 16 Hz. Se ocultan seis observaciones de cuatro articulaciones de un dedo, manteniendo su muñeca visible. Se requieren al menos dos observaciones previas del dedo y una escala de mano calculada solo con el prefijo observado de otros dedos. No se ofrece la posición futura del dedo al modelo. El benchmark sí conoce el comienzo y la duración del hueco.

Los brazos `relation`, `raw` y `nuisance` comparten arquitectura, agenda y **112.424 parámetros cada uno**. Este número se verificó contando las dimensiones de los tensores de los nueve archivos safetensors y contrastándolas con `frozen.json`. La diferencia entre relation y raw es el bloque de entradas: desplazamientos de pares frente a coordenadas duplicadas de igual dimensión. Nuisance conserva la historia del objetivo, máscaras, tiempo y persistencia, quitando la otra geometría.

Semillas: **432202, 432203, 432204**. Siete épocas por brazo. Selección por mínimo MAE de CAL: época 7 para relation/raw en las tres semillas; nuisance eligió época 6 en 432202 y época 7 en las otras dos. No se eligió una semilla por DEV.

## Resultado de reconstrucción

MAE en coordenadas normalizadas por la escala de mano del prefijo: no son píxeles, exactitud de seña ni error de traducción. La media entre semillas promedia errores de modelos separados; no es una evaluación de un ensemble de predicciones.

| Semilla | Relaciones | Raw de igual capacidad | Nuisance entrenado | Reducción frente a raw |
|---|---:|---:|---:|---:|
| 432202 | 0,216877 | 0,258409 | 0,360945 | 16,07% |
| 432203 | 0,225564 | 0,256739 | 0,361040 | 12,14% |
| 432204 | 0,224865 | 0,268575 | 0,364194 | 16,27% |
| Media | **0,222435** | **0,261241** | **0,362059** | **14,85%** |

Persistencia: **0,371618**. Velocidad previa constante: **0,789317**.

Reducciones relativas medias: **14,85% frente a raw**, **38,56% frente a nuisance** y **40,14% frente a persistencia**. Relaciones mejora frente a raw y nuisance en cada una de las siete grabaciones para cada semilla: 21 comparaciones favorables frente a cada comparador. Son siete grabaciones evaluadas tres veces, no 21 unidades independientes.

### Incertidumbre descriptiva

Se añadió después de la ejecución un bootstrap pareado de **50.000 remuestreos de las siete grabaciones**, semilla de análisis 432205, manteniendo fijas las tres semillas de entrenamiento. Ganancia positiva significa menor MAE de relaciones.

| Comparador | Ganancia MAE macro | Intervalo bootstrap 95% | Grabaciones favorables |
|---|---:|---:|---:|
| Raw | 0,040380 | [0,030577; 0,050778] | 7/7 |
| Nuisance | 0,143466 | [0,119495; 0,168288] | 7/7 |
| Persistencia | 0,151891 | [0,125301; 0,177297] | 7/7 |

Este análisis describe DEV histórico reutilizado. No es una confirmación preregistrada ni una garantía poblacional. Siete grabaciones son pocos clusters y podrían compartir señantes.

### Controles visuales causales

Durante el hueco se cambia solamente la geometría visible, conservando máscaras. Se usa geometría original, la última observación del prefijo, un retardo de tres observaciones o ceros.

| Condición del modelo de relaciones | MAE medio |
|---|---:|
| Original | **0,222435** |
| Estática al último punto observado del prefijo | 0,393555 |
| Retardo de tres observaciones | 0,366595 |
| Geometría cero durante el hueco | 0,534118 |

La degradación evidencia uso de geometría contemporánea para reconstruir. No prueba interpretación del orden lingüístico. Inversión y desorden del futuro no se aplicaron a esta tarea que declara causalidad. No hay una prueba de traducción de un stream vacío.

## Auditoría y pesos

La auditoría recuperó el ZIP original, verificó **20/20 hashes del manifiesto** y ejecutó **338 comprobaciones de aritmética, denominadores y selección por CAL**. El productor registró 720.576 valores/comprobaciones de reinferencia desde pesos y prefijos invariantes, con diferencia máxima cero. La auditoría posterior no volvió a ejecutar el modelo ni es una implementación independiente de inferencia.

Los nueve pesos están dentro del artefacto verificado:

| Archivo | SHA-256 |
|---|---|
| 432202_relation.safetensors | `1d154754f2ca3e78e5109bed23f4630ebb2fdbd6e7159726568b518c5560acbd` |
| 432202_raw.safetensors | `04c8b9deb41536711367a3f9ad248db75038f586befee6bcb5828961b6863cf0` |
| 432202_nuisance.safetensors | `d97ba40c17c963dca748114fe96d6bfde9ad3633f4f4c075ed98145ec5ce8151` |
| 432203_relation.safetensors | `3d51d2a93030e7e479437b7effa59187ebe15e0c1956528967e4470152e65b31` |
| 432203_raw.safetensors | `6092baf5d098b183f069b6f517b8dc7ad19054491b5714d7b5d3651930e98f49` |
| 432203_nuisance.safetensors | `9bdc230f7bf34c7e0f002039c8630ffeec4dd46ca87d66dd3c961374209fa5d4` |
| 432204_relation.safetensors | `526688f679db89bf7c4d72c2863188544cd953a5a54931b72f5605f82cfa2017` |
| 432204_raw.safetensors | `9645cec3b048034b4bba75603541d50dc9e2665cd02010bc873266712be819e1` |
| 432204_nuisance.safetensors | `2dfac0eed353fad464e504d442656b57a42fe76f60c29bcd92bbe799ee54a85b` |

## Límites y siguiente comprobación

Las coordenadas objetivo provienen de un extractor y se ocultaron artificialmente donde eran observables; no son mediciones de dedos realmente ocluidos. Se exige muñeca visible y no se prueba desaparición de la mano, detección fallida o duración de oclusión desconocida.

La red usa convoluciones izquierdas y normalización por instante; la normalización corporal heredada también es por frame. El replay utiliza timestamps efectivos de frames nativos cercanos a 16 Hz. Esto no mide cámara real, causalidad del extractor original, latencia de extremo a extremo ni detección de límites.

Este componente produce coordenadas: no proporciona aquí Top-1/3/5, macro-F1, chrF++, WER/CER, BLEU, BERTScore ni errores críticos de negación/número/referente. Su mejora no autoriza una promoción de traducción ni una afirmación de comparación semántica con V6.2.

La siguiente prueba debe medir aporte a una tarea visual-semántica, manteniendo separados observación real, máscara original, imputación e incertidumbre. La imputación no debe convertirse automáticamente en una pseudo-observación confiable. El cierre de T46B y un ensayo de generación libre con controles de geometría, duración/máscara y texto son necesarios para establecer avance hacia traducción fiel.

