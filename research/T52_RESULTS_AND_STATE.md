# T52: contraste visual de fuente, resultados y estado

**T52 terminó y fue auditado, pero no logró una mejora semántica robusta. No se promueve ningún modelo.** Se implementó y entrenó realmente el contraste de fuentes visuales con máscaras y reloj compartidos. Hubo reducciones de WER en tres comparaciones visuales y una regresión importante en la cuarta; la frecuencia de ranking correcto no mejoró, los controles temporales no respaldan fidelidad y los diagnósticos críticos siguen fallando. V6.2 permanece intacta.

## Ejecución real y comparación

[Run 47039823279](https://github.com/GatDeguin/repos_train/actions/runs/47039823279), job productor `144025057087` (**T52 research**), commit `0362510b6bc07471b1bec4161e3aef3bb889c45d`. Los ocho relays pertenecen al mismo workflow y solo copian el log cifrado; no son entrenamientos adicionales.

Se entrenaron 12 redes: CE y CE + contraste de fuente, relaciones/raw/máscaras y reloj, semillas 511203/511204. Cada red tiene 216.144 parámetros y recibió 12 épocas/1.560 actualizaciones sobre los mismos 4.150 FIT de 43 grabaciones. CAL contiene 144 clips de seis grabaciones disjuntas. No hay señantes certificados ni banco nuevo.

La CE usa la fuente original en ambos objetivos. El contraste agrega softplus de NLL positiva menos negativa, con máscara común y reloj/duración del anchor, target completo con EOS y peso fijo 1. Los donors tienen referencia distinta y preferentemente la misma grabación; no son contradicciones semánticas certificadas. Los pares no se eligieron por scores ni calidad geométrica.

Los 12 checkpoints se eligieron por mínimo NLL CAL y se congelaron antes de ranking pareado, generación y controles. El tokenizador BPE 1.024, ajustado solo en FIT, conserva el hash T51 `26954d6572be6e40737603f5607464243fc85751764705de7659c050ea9538af`; el límite de 123 tokens proviene de FIT. T42 visual/lenguaje se reinfirieron con sus propios pesos, tokenizador y límite 90.

Se descargó y parseó el CSV global de anotaciones antes de filtrar. No se usaron targets TEST para fitting/selección ni se adquirió geometría DEV/TEST. CAL es histórico y selecciona checkpoints: las métricas siguientes no constituyen un test ciego.

## Generación libre con fuente original

Denominadores: **144 clips, 2,049 palabras y 12,115 caracteres**. WER puede superar 100% por inserciones. No se selecciona retrospectivamente una semilla favorable.

| Modelo | Exactas /144 | Ediciones | WER | CER | chrF++ | BLEU-4 | Distintas | EOS /144 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 511203_ce_relation | 1 | 3636 | 177.4524% | 135.2291% | 6.40692 | 0.66335 | 60 | 118 |
| 511204_ce_relation | 0 | 2519 | 122.9380% | 104.7544% | 9.10662 | 0.54407 | 47 | 138 |
| 511203_contrast_relation | 0 | 3040 | 148.3651% | 120.5448% | 6.43186 | 0.50801 | 94 | 120 |
| 511204_contrast_relation | 0 | 2314 | 112.9331% | 100.7759% | 7.61339 | 0.51685 | 82 | 138 |
| 511203_ce_raw | 1 | 3015 | 147.1449% | 115.5840% | 6.68840 | 0.84857 | 51 | 126 |
| 511204_ce_raw | 0 | 2002 | 97.7062% | 83.1861% | 8.59475 | 0.16949 | 49 | 144 |
| 511203_contrast_raw | 1 | 2734 | 133.4309% | 109.2695% | 6.44486 | 0.89547 | 82 | 120 |
| 511204_contrast_raw | 0 | 2614 | 127.5744% | 109.3933% | 7.39842 | 0.50226 | 89 | 136 |
| 511203_ce_nuisance | 0 | 10616 | 518.1064% | 485.6624% | 5.72005 | 0.05422 | 11 | 16 |
| 511204_ce_nuisance | 0 | 2015 | 98.3407% | 83.8960% | 6.62630 | 0.06091 | 8 | 144 |
| 511203_contrast_nuisance | 0 | 10616 | 518.1064% | 485.6624% | 5.72005 | 0.05422 | 11 | 16 |
| 511204_contrast_nuisance | 0 | 2015 | 98.3407% | 83.8960% | 6.62630 | 0.06091 | 8 | 144 |
| t42_visual | 0 | 2033 | 99.2191% | 93.0087% | 2.04943 | 0.00000 | 2 | 124 |
| t42_language | 0 | 2046 | 99.8536% | 91.9521% | 2.23685 | 0.00000 | 1 | 144 |

## Discriminación condicionada de fuente

El ranking utiliza el target completo bajo teacher forcing y máscaras/reloj iguales; mide preferencia entre dos fuentes, no traducción libre. Ties: tolerancia 1e−6 NLL. Crédito: (victorias + 0,5 empates)/144.

| Modelo | Victorias | Empates | Derrotas | Crédito | Margen NLL medio |
|---|---:|---:|---:|---:|---:|
| 511203_ce_relation | 81 | 0 | 63 | 56.2500% | 0.026740 |
| 511203_contrast_relation | 76 | 0 | 68 | 52.7778% | 0.052830 |
| 511204_ce_relation | 82 | 0 | 62 | 56.9444% | 0.020925 |
| 511204_contrast_relation | 82 | 0 | 62 | 56.9444% | 0.050023 |
| 511203_ce_raw | 86 | 0 | 58 | 59.7222% | 0.021340 |
| 511203_contrast_raw | 81 | 0 | 63 | 56.2500% | 0.050106 |
| 511204_ce_raw | 90 | 0 | 54 | 62.5000% | 0.046959 |
| 511204_contrast_raw | 83 | 0 | 61 | 57.6389% | 0.053303 |
| 511203_ce_nuisance | 0 | 144 | 0 | 50.0000% | 0.000000 |
| 511203_contrast_nuisance | 0 | 144 | 0 | 50.0000% | 0.000000 |
| 511204_ce_nuisance | 0 | 144 | 0 | 50.0000% | 0.000000 |
| 511204_contrast_nuisance | 0 | 144 | 0 | 50.0000% | 0.000000 |

## Controles negativos

WER sobre las mismas 144 referencias. Vacío se informa antes del gate para mostrar el comportamiento crudo.

| Modelo | Original | Cero | Estático | Desordenado | Desorden con máscara fija | Invertido | Otra fuente | Vacío crudo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 511203_ce_relation | 177.4524% | 266.0810% | 211.0786% | 139.7755% | 149.1947% | 149.2923% | 169.3509% | 98.1942% |
| 511204_ce_relation | 122.9380% | 107.0766% | 142.8990% | 110.4441% | 110.7857% | 139.0434% | 110.8834% | 99.9512% |
| 511203_contrast_relation | 148.3651% | 158.3699% | 254.6120% | 124.2557% | 130.3075% | 133.5774% | 137.3353% | 121.1323% |
| 511204_contrast_relation | 112.9331% | 196.9253% | 161.7862% | 112.3475% | 106.9790% | 108.1503% | 126.8424% | 385.2611% |
| 511203_ce_raw | 147.1449% | 119.8145% | 153.2943% | 121.4739% | 108.1503% | 111.0298% | 147.3890% | 120.7418% |
| 511204_ce_raw | 97.7062% | 101.6105% | 97.5598% | 104.2460% | 103.0747% | 101.0249% | 97.2182% | 297.7550% |
| 511203_contrast_raw | 133.4309% | 485.7491% | 185.8468% | 124.1093% | 127.3304% | 115.9590% | 138.7506% | 99.6096% |
| 511204_contrast_raw | 127.5744% | 312.1523% | 100.9761% | 114.6901% | 105.0756% | 104.0020% | 144.4607% | 110.1025% |
| 511203_ce_nuisance | 518.1064% | 518.1064% | 518.1064% | 537.5305% | 518.1064% | 524.3045% | 518.1064% | 98.3895% |
| 511204_ce_nuisance | 98.3407% | 98.3407% | 98.3407% | 98.7311% | 98.3407% | 99.3167% | 98.3407% | 99.4143% |
| 511203_contrast_nuisance | 518.1064% | 518.1064% | 518.1064% | 537.5305% | 518.1064% | 524.3045% | 518.1064% | 98.4383% |
| 511204_contrast_nuisance | 98.3407% | 98.3407% | 98.3407% | 98.7311% | 98.3407% | 99.3167% | 98.3407% | 99.4143% |

## Interpretación y límites medidos

- Las seis CE reentrenadas reproducen T51 con pesos byte-idénticos y predicciones idénticas en las ocho condiciones. La comparación CE/contraste usa por tanto una referencia repetida y verificada, sobre las mismas fuentes, agendas e inicializaciones; no reutiliza una cifra histórica sin reentrenar.
- Relaciones reduce las ediciones de palabra de 3.636 a 3.040 y de 2.519 a 2.314: WER 177,4524→148,3651% y 122,9380→112,9331%. Raw reduce 3.015→2.734 en la primera semilla (147,1449→133,4309%), pero aumenta 2.002→2.614 en la segunda (97,7062→127,5744%). Los cuatro contrastes visuales quedan por encima de 100% WER y por encima de T42 visual (2.033/2.049, 99,2191%). No se convierte una reducción de errores en una afirmación de fidelidad.
- La frecuencia de preferir la geometría correcta no mejora: relaciones 81→76 y 82→82 victorias sobre 144; raw 86→81 y 90→83. Todos esos pares visuales carecen de empates. El margen NLL medio aumenta, mientras la NLL CAL original empeora en los cuatro modelos visuales. El margen, aislado, da una lectura favorable que no coincide con la frecuencia de discriminación ni con traducción fiable.
- Los cuatro modelos visuales con contraste producen menos ediciones de palabra al desordenar o invertir los frames que con el orden original. En raw 511204, hacer la fuente estática reduce 2.614→2.069 ediciones. Sustituir la fuente empeora tres contrastes visuales, pero mejora relaciones 511203 (3.040→2.814). Hay dependencia de geometría en algunos resultados, sin ventaja temporal consistente ni fidelidad demostrada.
- Relaciones mejora WER en cuatro de las seis grabaciones en cada semilla y empeora en dos; raw 511203 mejora en dos, empata en una y empeora en tres; raw 511204 empeora en cinco. La dirección agregada de cada comparación visual se mantiene al retirar una grabación por vez. Son seis grupos históricos, sin intervalos de significación ni nuevos señantes certificados.
- El control de máscaras/reloj empata los 144 pares en ambos objetivos y ambas semillas. Sus salidas originales son idénticas entre CE y contraste; los pesos no son byte-idénticos. El gradiente contrastivo nuisance del smoke fue pequeño, no exactamente cero. La auditoría mide la divergencia numérica de pesos; no la oculta ni la presenta como aprendizaje semántico.
- El diagnóstico léxico conserva 1 de 16 instancias explícitas de negación solo en relaciones 511203 con contraste, pero ese mismo modelo omite las otras 15 e inserta 23 instancias no coincidentes. Los otros modelos omiten las 16. Ninguno conserva las 35 menciones exactas escritas con dígitos en sus clips correspondientes. Esto es discrepancia de inventarios léxicos, no certificación de alcance de negación o hechos frente al video.
- La puerta de integridad emite en los 144 originales y se abstiene en los 144 casos de geometría cero y en los 144 vacíos, por modelo. La precisión exacta condicional original sigue siendo 0/144 o 1/144. Bloquear entrada sin geometría no equivale a calibrar el riesgo de una traducción incorrecta.

La sensibilidad por las seis grabaciones y los seis cálculos leave-one-recording-out por semilla/modo están en `T52_STATE.json`. Se retiran errores y denominadores de una grabación sin reentrenar ni reseleccionar. Es sensibilidad descriptiva; no validación cruzada, intervalo o significación. Los 144 clips no se consideran observaciones independientes.

## Tokens y abstención

Top-k y macro-F1 siguientes son de subpalabras con prefijo correcto, no Top-k de señas ni traducciones completas.

| Modelo | Top-1 /4718 | Top-3 /4718 | Top-5 /4718 | Macro-F1 tokens | Época | NLL CAL |
|---|---:|---:|---:|---:|---:|---:|
| 511203_ce_relation | 994 | 1621 | 1969 | 0.127364 | 12 | 4.044521 |
| 511204_ce_relation | 972 | 1613 | 1947 | 0.120633 | 11 | 4.078011 |
| 511203_contrast_relation | 936 | 1570 | 1907 | 0.119025 | 11 | 4.119832 |
| 511204_contrast_relation | 959 | 1584 | 1895 | 0.121713 | 11 | 4.125655 |
| 511203_ce_raw | 973 | 1636 | 1961 | 0.125746 | 12 | 4.057025 |
| 511204_ce_raw | 945 | 1608 | 1936 | 0.124856 | 12 | 4.082791 |
| 511203_contrast_raw | 933 | 1577 | 1916 | 0.117924 | 11 | 4.114598 |
| 511204_contrast_raw | 929 | 1555 | 1903 | 0.117156 | 11 | 4.138396 |
| 511203_ce_nuisance | 935 | 1598 | 1931 | 0.119424 | 12 | 4.064315 |
| 511204_ce_nuisance | 949 | 1589 | 1915 | 0.126444 | 11 | 4.091335 |
| 511203_contrast_nuisance | 935 | 1598 | 1931 | 0.119424 | 12 | 4.064313 |
| 511204_contrast_nuisance | 949 | 1589 | 1915 | 0.126444 | 11 | 4.091330 |

Los gates ejecutados, cobertura y precisión exacta condicional están en el estado JSON. La puerta comprueba geometría manual observada; no calibra fidelidad semántica. Los desgloses por grabación y por token están disponibles; no se inventan clases de señas o señantes ausentes de las anotaciones.

La auditoría léxica fijada antes de T51 cuenta marcadores autónomos de negación y dígitos. No certifica alcance de negación, equivalencias palabra/cifra, unidades, hechos del video, referentes, omisiones semánticas o alucinaciones. No se calculó BERTScore.

## Recursos y evidencia reproducible

Pared del proceso antes de exportar: 1589.880 s; CPU usuario 2534.823 s y sistema 82.265 s; RSS máximo 5,589,852 KiB. Runtime Linux/Python 3.13.18, Torch 2.10.0+cpu, NumPy 2.3.5, 3 hilos. Los tiempos por modelo y de generación están en el estado JSON.

La latencia de generación es amortizada con batch 32 y clips completos. No incluye captura ni extracción de una cámara. La media del clip completo inicializa el decoder; esta prueba no demuestra traducción continua causal o tiempo real.

El auditor quedó publicado antes de abrir predicciones, mientras el productor seguía activo: commit `cb218c421bebf8a8b68842c3ea95ddb4c646e857`, manifiesto `5ba3e826e7ea9fd832a8ac31db5061cb0462972eb4c8cc8eaa212c6f62eda35b`. Se leyó el manifiesto remoto y se verificó que el cambio documental no disparó otro entrenamiento.

Auditoría independiente: 256,486 comprobaciones, 98 reportes y 14,112 filas; SHA256 `7552bc1fb7df95bd1709c88a1d9b0df13a27c8d1845dc10baa9fb9e56257edf9`. Recalculó WER/CER/exactitud/diversidad/EOS y decodificó tokens guardados. No reinfirió Torch local ni repitió chrF++/BLEU. Las comprobaciones no son muestras estadísticas adicionales.

ZIP privado original: 14,158,067 bytes, SHA256 `3907e9afd35005ff5a99e70a64bfa594e73a25f6a73671186d7383121b442590`; 32 miembros de contenido verificados. Log original reconstruido: 19,362,967 bytes, SHA256 `f921e25476dd80ac362e07e7f90a73e04d2d8976dd8188a95672cecd27b360a7`. Descifrado autenticado local; clave privada nunca enviada al runner ni incluida en el paquete. Los arrays geométricos no se exportaron.

Todos los jobs nuevos usan runners estándar en repositorio público, sin servicios de pago ni nuevos artifacts/cache. Los padres T41/T42 existentes se verificaron por hash. La verificación final del run y sus artifacts está entre los recibos privados.

## Continuidad y siguiente intervención

V6.2, el candidato RGB original y la caché real LSA64 de 3.200 secuencias conservan sus hashes. No se modificaron main ni dependencias de producción. Las métricas de reconocimiento aislado no son comparables con estas métricas de traducción.

T50 demostró memorización de 64 FIT (63/64 en las cuatro redes visuales bajo el límite del tokenizador anterior). T51 corrigió la cobertura del tokenizador y entrenó todos los 4.150 FIT, sin mejora semántica robusta. T50D recuperó y decodificó 233 fuentes antes fallidas por HTTP429; quedaron 612 FIT sin recibo conocido, con manifiesto fijado. Esos recibos no constituyen caché geométrica persistente ni mejoras de traducción.

La siguiente hipótesis principal cambia el presupuesto de optimización, conservando arquitectura, representación y los brazos pareados: fijar 48 épocas/6.240 actualizaciones y snapshots en 12/24/48 antes de ejecutar, con selección NLL CAL, y medir FIT y CAL del mismo checkpoint congelado en teacher forcing y generación, incluida otra geometría con máscara/reloj idénticos. La revisión independiente se fijó sin leer resultados T52 y está en t52/next_step_review. Su propósito es distinguir falta de ajuste, memorización y mejora textual sin correspondencia; no se promete una ganancia semántica ni se abre TEST. Los 612 recibos recuperables mediante T52D se tratan como cobertura de datos, separados de esta comparación: incorporarlos a la vez cambiaría otra variable. Esta extensión de entrenamiento todavía no se ha ejecutado en el cierre T52.

## Reproducción

El código productor está fijado en el commit del run. Los auditores están en `t52/postrun_audit`; `t52/recovery/assemble_t52_logs.py` reconstruye los ocho fragmentos y `recover_t52.py` verifica el envelope, el estado del job y los hashes. `t52/build_closure.py` regenera estos agregados desde el paquete privado y la decisión documentada. `t52/build_evidence.py` reúne los inputs privados de reproducción sin duplicar código Git. Ninguna reproducción aritmética reemplaza evaluación nueva o cámara física.
