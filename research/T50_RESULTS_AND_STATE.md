# T50: aprendibilidad real en FIT, trazabilidad y límites

## Decisión

**No se promueve ningún modelo ni se declara mejora semántica robusta.** Sí se ejecutó y cerró una prueba nueva de generación condicionada por geometría real: los cuatro modelos visuales alcanzaron el techo representable del tokenizador en 64 frases de FIT. La prueba demuestra capacidad de memorizar esas correspondencias y dependencia de la fuente, no traducción de frases nuevas.

V6.2 Windows UTF-8/Python 3.14 permanece como base confirmada por el usuario. El ZIP estable conserva SHA-256 `e0ff0ff1412ad8b72e3a3ab911ea6e5fedf8f7633c71b746345470b929bff2e3`; el candidato RGB original conserva `d1f3f63f24da32b8c8a888b5bc7925c372a5ff49c7309fe29ff78b945bab5f04`. No se modificó producción ni `main`.

## Ejecución nueva y reproducible

- [Run T50 47029455146](https://github.com/GatDeguin/repos_train/actions/runs/47029455146), job `143990417035`, éxito.
- [Productor 48e6d957c16735b0b4983032262ff6f60957ab66](https://github.com/GatDeguin/repos_train/commit/48e6d957c16735b0b4983032262ff6f60957ab66), rama `lsat-t50-fit-only-learnability`.
- [Implementación exacta](https://github.com/GatDeguin/repos_train/blob/48e6d957c16735b0b4983032262ff6f60957ab66/tools/t50_fit_probe.py), SHA-256 `6a8a193ad7ad1cbc7ab976c0c7679f5892c7c779b3aad426ce0c27db61dc3f35`.
- Datos: 64 clips pertenecientes al FIT histórico T42, 42 grabaciones; sin identidades de señante certificadas. 64/64 fuentes verificadas, 10.665 frames nativos, 93.567.152 bytes de fuente recibidos. No se adquirieron poses CAL/DEV/TEST ni se usaron sus targets para entrenamiento, selección o evaluación en T50. Sí se descargó y analizó el CSV global de anotaciones fijado por hash, que contiene todas las particiones; la lista permitida de 1.023 IDs FIT se aplica antes de elegir o tokenizar referencias. No debe describirse como ausencia de todos los bytes de anotaciones TEST.
- Selección de los 64 IDs fijada antes de adquirir geometría: BPE de 5 a 32 tokens, duración de 1,3 a 12 segundos, al menos 48 frames nativos; orden por hash y recorrido de grabaciones. Es un subconjunto corto favorable a una prueba de capacidad, no una muestra representativa del corpus.
- Seis modelos: dos semillas (`501203`, `501204`) por tres entradas (`relation`, `raw`, `nuisance`). Cada uno tiene 216.144 parámetros, inicialización y agenda pareadas por semilla, 160 épocas, 640 actualizaciones y selección de la última época fijada de antemano. No hay LM preentrenado o congelado.
- Decodificador GRU y atención aprendidos desde cero. El muestreo de 48 cuadros y el estado inicial que usa el clip completo hacen que esta sea una prueba offline; una convolución causal dentro de la red no convierte el sistema en traductor en vivo.

## Resultados medidos en los mismos 64 clips usados para entrenar

Los denominadores son **607 palabras**, **3.543 caracteres** y **1.248 tokens subléxicos incluyendo EOS**. No deben compararse directamente con los 238 clips DEV o los resultados RGB de seña aislada.

| Entrada y semilla | Oraciones exactas | Ediciones de palabra / WER | Ediciones de carácter / CER | chrF++ | BLEU-4 |
|---|---:|---:|---:|---:|---:|
| Relaciones 501203 | 63/64 | 3/607 = 0,4942% | 3/3543 = 0,08467% | 99,8357 | 99,5849 |
| Raw 501203 | 63/64 | 3/607 = 0,4942% | 3/3543 = 0,08467% | 99,8357 | 99,5849 |
| Sin geometría 501203 | 54/64 | 102/607 = 16,8040% | 472/3543 = 13,3220% | 87,6604 | 85,9007 |
| Relaciones 501204 | 63/64 | 3/607 = 0,4942% | 3/3543 = 0,08467% | 99,8357 | 99,5849 |
| Raw 501204 | 63/64 | 3/607 = 0,4942% | 3/3543 = 0,08467% | 99,8357 | 99,5849 |
| Sin geometría 501204 | 53/64 | 114/607 = 18,7809% | 475/3543 = 13,4067% | 87,2424 | 84,5567 |

Los cuatro modelos visuales tienen Top-1/3/5 condicionado por prefijo correcto de **1.248/1.248 tokens**. Esto no es Top-k de señas ni una evaluación libre de frases desconocidas. No se calcula macro-F1 de clases de señas porque no hay tales etiquetas en esta tarea de generación.

Raw y relaciones empatan. **No hay evidencia de superioridad semántica de las relaciones en esta prueba.** Los controles sin geometría memorizan 53–54 frases utilizando máscaras y tiempos: el resultado confirma que esos canales pueden identificar muestras durante entrenamiento. No deben confundirse con comprensión del contenido.

## Controles visuales negativos realmente ejecutados

Oraciones exactas, siempre sobre 64 referencias originales:

| Modelo | Original | Cero geometría | Estático | Desordenado | Invertido | Geometría desordenada con máscara original | Otra geometría | Vacío sin puerta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Relaciones 501203 | 63 | 1 | 2 | 0 | 1 | 1 | 0 | 1 |
| Raw 501203 | 63 | 1 | 5 | 0 | 1 | 2 | 0 | 1 |
| Sin geometría 501203 | 54 | 54 | 54 | 9 | 8 | 54 | 54 | 0 |
| Relaciones 501204 | 63 | 2 | 4 | 0 | 2 | 1 | 2 | 0 |
| Raw 501204 | 63 | 1 | 7 | 1 | 4 | 2 | 2 | 0 |
| Sin geometría 501204 | 53 | 53 | 53 | 7 | 6 | 53 | 53 | 0 |

El control de otra fuente usa una referencia distinta en 64/64 casos y la misma grabación en 44/64. Conserva máscara y reloj originales; es una intervención contrafactual de geometría, no una contradicción lingüística certificada. En los modelos nuisance las hipótesis y tokens permanecen exactamente iguales entre original/cero/estático/desorden geométrico/otra geometría, como exige la identidad de sus entradas.

La red cruda genera texto con entradas vacías. Separadamente, se ejecutó una puerta que comprueba geometría manual observada antes de invocar el decodificador: **64/64 abstenciones y cero entradas al decodificador**, tanto en vacío como en geometría cero, para los seis modelos. Es integridad de entrada, no una calibración de fidelidad semántica.

## Error representacional identificado

El único error visual compartido sustituye `U+002F SOLIDUS` por el marcador de desconocido. El tokenizador T42 fijado por SHA-256 `3e32161916a925fa12852355d779b072041ab8e4821f318438518ea114eb17a8` tiene 1.024 piezas, `byte_fallback=false`, y ninguna pieza emitible que contenga `/`. No puede reconstruir literalmente esa referencia. El techo representable en FIT64 es 63/64 y los cuatro visuales lo alcanzan.

Este diagnóstico no cambia retroactivamente WER, CER o exactitud. Motiva un tokenizador reversible entrenado exclusivamente con FIT para el siguiente experimento. No es una regla por palabra ni una corrección manual de predicciones.

## Evidencia, recursos y límites

El artefacto privado mide **5.355.346 bytes**, SHA-256 `610f1ef18b8db69763233bcc4a3f9229c19454e6ff4461d8d1abed56fc2bf1b7`. Contiene seis checkpoints, protocolos, agendas, recibos, predicciones/referencias privadas y resultados. Fue recuperado, autenticado, descifrado y verificado contra **16 hashes internos**; luego se guardó de forma persistente con recibo confirmado. El tokenizador T42 se recupera del artefacto parental, no está incluido en este ZIP.

Log exacto: SHA-256 `22bab721edc5dd071b27d28cad6caffaa886f635b945e2d00c6f339b9e17d91c`, 7.342.870 bytes. Se exportó ciphertext, sin clave privada ni corpus en texto claro. No hubo upload de Actions artifacts o cachés.

La auditoría local independiente aprobó **56.721 comprobaciones** sobre 48 informes y 3.072 filas, recalculando WER, CER, exactitud, diversidad, EOS, pareados, capacidades, agenda y hashes desde la evidencia privada. Los digests iniciales se comparan como recibos del productor; no se exportaron los estados iniciales. No se afirma una segunda inferencia local. Un auditor del tokenizador contrastó además la decodificación de los 3.072 conjuntos de tokens con las predicciones guardadas.

Runtime real: Python 3.13.18, Torch 2.10.0+cpu, NumPy 2.3.5, SacreBLEU 2.5.1, tres hilos, Linux. El proceso principal tardó **94,190 s**, con pico RSS **568.988 KiB**, 238,211 s CPU usuario y 1,854 s sistema. La generación original, con batches de 16, tardó 0,857–0,884 ms amortizados por clip; excluye extracción y cámara y **no es latencia individual de streaming**.

No se midieron BERTScore, fidelidad de hechos, contradicción visual de negación/números/referentes, cámara física ni generalización. Los resultados T42/T49 históricos usan otros conjuntos y regímenes; no son comparadores causales de esta prueba FIT.

## Estado del corpus y siguiente intervención

La auditoría acumulada del catálogo identifica 6.747 clips TRAIN en 51 grabaciones, 898 DEV en ocho y 814 TEST en cinco. No hay identidades de señante anotadas. Las 51 grabaciones TRAIN tienen exposición histórica conocida: 45 participaron en FIT y seis son CAL. Las dos grabaciones que faltaban en recibos recientes ya habían aportado datos a T30; no son un banco nuevo.

Excluyendo las seis grabaciones CAL completas, quedan 5.949 clips candidatos FIT. Antes de T50D faltaban recibos de fuente para 845; 233 provenían de errores HTTP 429 concretos. T50D recuperó los 233 y dejó 612 FIT sin recibo conocido. T50D recupera ese denominador mediante la rama aislada `lsat-t50d-transport-recovery`, productor `d9f11979c95280b668dda36ff0a34568ab46a8a7`, [run 47031100934](https://github.com/GatDeguin/repos_train/actions/runs/47031100934). Sus recibos no equivalen a persistir coordenadas o completar la caché LSA-T.

La siguiente prueba T51 amplía el entrenamiento directo al FIT congelado T41 de 4.150 clips y mide sobre CAL de grabaciones separadas, conservando controles pareados y selección por CAL. El manifiesto de TEST queda reservado como metadatos antes del entrenamiento; no se certifica ceguera completa del proyecto ni se autoriza usar TEST para seleccionar. El estado final de T50D/T51 se documentará en un cierre posterior, sin atribuir por anticipado resultados.


## Actualización verificada en el cierre T51

T50D terminó y sus recibos se reconstruyeron con hashes idénticos. T51 terminó con seis modelos y nueva tokenización reversible sobre FIT4150/CAL144, pero no mostró mejora semántica robusta. Los pesos y las predicciones se recuperaron y persistieron; la [comparación completa T51](T51_RESULTS_AND_STATE.md) y `T51_STATE.json` sustituyen los estados de preparación anteriores. No se promueve ningún modelo.
