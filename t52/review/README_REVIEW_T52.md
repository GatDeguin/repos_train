# Revisión independiente previa a T52

## Dictamen y alcance

No encontré un bloqueo material en el snapshot revisado para ejecutar el experimento de investigación. Esto es una revisión de código y de contratos de software: **todavía no hay resultados T52 ni evidencia nueva de mejora semántica**. El smoke real de PyTorch debe pasar en el runner antes de adquirir y entrenar. PyTorch no está instalado en este entorno local y no se simuló.

El archivo principal revisado tiene SHA256 `3247ce50f58848f9acd0a2e9a7577da675c37711f7b22ce303fd02b0d1e4b359`. La relación completa de archivos y hashes de la revisión está en `REVIEW_SHA256SUMS.json`.

## Comparación de entrenamiento

Las dos ramas usan la misma CE de T51 sobre la entrada ORIGINAL. La rama de contraste añade, con peso fijo 1, la media por anchor de `softplus(NLL_pos − NLL_neg)`. Positivo y negativo contienen geometrías distintas bajo la intersección de máscaras; ambos usan exactamente el reloj y duración del anchor. La secuencia de entrada al decoder y el target completo, incluido EOS, son los mismos del anchor para ambos forward. La NLL de cada lado es una media por clip sobre todos sus tokens reales; PAD se excluye y no hay truncamiento.

Esta organización separa el cambio de objetivo de un cambio de la vista utilizada por CE. Las dos ramas comparten 4.150 FIT, 144 CAL, semillas 511203/511204, representación, capacidad de 216.144 parámetros, inicialización, agenda, batch 32, AdamW, clip de gradiente y 12 épocas. La función de entrenamiento CE nueva conserva la normalización y selección de T51. El smoke ejecuta las funciones de entrenamiento reales T51 y T52-CE sobre un fixture y exige igualdad de pesos, NLL, inicialización y época seleccionada; su ejecución efectiva está pendiente del runner.

El término adicional concatena positivo y negativo en el batch. La arquitectura no contiene dropout ni BatchNorm. Para nuisance las features deben ser idénticas byte a byte, por lo que el objetivo matemático añadido es la constante ln(2) y su gradiente teórico se cancela. El smoke mide ese gradiente numéricamente con tolerancia máxima absoluta menor que 1e−6. **Esa tolerancia no prueba igualdad bit a bit de todo el entrenamiento nuisance**; las diferencias efectivas entre pesos y predicciones de ambos brazos deberán medirse después. El smoke también exige un gradiente visual no nulo en un fixture, lo que acredita conexión del software, no aprendizaje semántico.

## Cohortes, donantes y selección

Verifiqué seis identidades con archivos T51 ya recuperados: código principal anterior, features, clase Net, selección, agenda y tokenizer. Todas coinciden con los SHA fijados en T52; se conserva el tokenizer FIT de 1.024 piezas y el techo FIT de 123 tokens para los modelos nuevos. T42 conserva su tokenizer propio y el techo original de 90. La NLL entre vocabularios distintos no es comparable.

El plan FIT se fija antes de optimizar. Para cada anchor se excluye la misma referencia normalizada, se prefiere la misma grabación y se minimiza una distancia fija de duración y longitud completa del target. El desempate usa SHA256 de los dos IDs. No se filtran casos por scores, geometría o cantidad de puntos comunes. Los casos con intersección vacía se conservan y cuentan. Las referencias diferentes no certifican significados opuestos.

Los doce checkpoints se seleccionan por mínima NLL CAL sobre la entrada ORIGINAL; el primer mínimo exacto gana. Los doce se escriben, se hashean y pasan `require_all_frozen` antes de construir el plan de pares CAL o ejecutar generación libre y controles. El helper de generación recibe fuente/modelo/tokenizer y techo, sin referencias. El texto de CAL sigue siendo histórico y se usa para seleccionar checkpoints; no constituye un banco nuevo ni un test ciego. No se abren arrays ni recibos de adquisición DEV/TEST. El protocolo informa honestamente que el CSV público global de anotaciones se descarga y parsea, aunque solo la whitelist FIT/CAL se usa en el experimento.

El ranking fuente-target informa victorias, empates y derrotas con tolerancia NLL de 1e−6, y score `(wins + 0,5 × ties)/N`. Para nuisance se exige 144 empates; corresponde a 0,5, no a cero aciertos. Esta discriminación condicionada por el target no es precisión semántica ni generación libre. La evaluación por grabación se conserva.

## Controles, abstención y alcance temporal

Se mantienen original, vacío, geometría cero conservando máscara/duración, estático, desordenado, máscara conservada con coordenadas desordenadas, invertido y fuente de otro clip. Se conservan salidas privadas, tokens y EOS para auditar WER, CER, exactitud y diversidad. El gate de integridad se ejecuta antes del decoder para original/cero/vacío; cero y vacío deben tener cero invocaciones. El gate no es calibración de confianza semántica.

Las muestras tienen 48 frames tomados del clip completo y la red usa un resumen completo como estado inicial. Los tiempos repetidos tienen derivadas enmascaradas por el extractor T51 sin cambios. Nada de esto acredita operación causal desde cámara, límites de señas o latencia extremo a extremo. La latencia registrada es generación amortizada por batch.

## Transporte y privacidad

El ZIP contiene informes, recibos, tokenizer y pesos. La caché de coordenadas está fuera del directorio exportado. El sobre AES-GCM/RSA utiliza el mismo destinatario público y un límite declarado de 24.000.000 bytes emitidos. No se carga ni se imprime clave privada. Las excepciones se reducen a fase/clase/hash; una exportación fallida no reintenta en texto plano. Una exportación parcial no equivale a experimento completo. Para aceptar un resultado se necesitan `T52_TRANSFER` completo, `T52_COMPLETE`, integridad de todos los payloads y job productor exitoso.

El workflow ejecuta un relay dependiente del productor con ocho shards y máximo cuatro en paralelo, también después de un fallo del productor. Verifica repositorio, run, attempt, commit y job único terminado. Solo realiza GET con permisos de lectura; el token GitHub no acompaña el redirect firmado. La descarga de ese redirect se hace con una petición anónima nueva y no sigue otro redirect. No hay upload-artifact ni caché de Actions. El relay transporta bytes opacos de un log existente: no entrena, no descarga corpus y no descifra.

La prueba independiente real del envelope usó únicamente bytes sintéticos y la clave pública:

| Prueba | Resultado medido |
|---|---:|
| Plaintext sintético aceptado | 17.500.000 bytes |
| Envelope realmente emitido y capturado | 23.578.523 bytes |
| Fuente con prefijo temporal sintético de 43 bytes por línea | 23.823.580 bytes |
| Shards reensamblados exactamente | 8/8 |
| Base64 por shard en ese fixture máximo | aproximadamente 3,97 MB |
| Plaintext de 18.000.000 bytes | rechazado antes de emitir |

La prueba también verifica que `pack()` restablece el límite T52 aunque otro wrapper haya cambiado previamente el global a 16 MB. No leí la clave privada ni datos/modelos reales. El límite del relay es 32 MB para todo el log, incluidos instalación, entrenamiento y marcas temporales. El ZIP final todavía debe pasar su propia comprobación; no se permite truncar evidencia. **Estas cifras locales no establecen un límite de transporte del conector**, ni garantizan que el ZIP futuro vaya a medir menos que el fixture.

## Pruebas ejecutadas y reproducción

Reejecuté **28 pruebas locales y pasaron todas**. Incluyen pares y máscaras comunes, fuente sin soporte conservada, guard de los doce checkpoints, fallo/cierre de exportación, identidad y autenticación del relay, bounds y roundtrip de shards. Un primer intento de descubrir tests directamente en la carpeta delta T52 no encontró `t51_features`; el runner reproducible de revisión añade explícitamente el directorio T51 intacto como dependencia y los 28 tests pasan. El checkout GitHub debe contener esos archivos heredados, como exige el workflow.

También pasaron seis comparaciones independientes de identidad T51 y la prueba de capacidad del envelope. No ejecuté inferencia, entrenamiento ni smoke Torch local.

```bash
python /workspace/scratch/a2269b678626/t52/review/run_prelaunch_tests.py
python /workspace/scratch/a2269b678626/t52/review/audit_prior_identity.py
python /workspace/scratch/a2269b678626/t52/review/audit_t52_envelope.py
```

Los resultados están en `local_contracts.json`, `local_contracts.log`, `prior_identity.json` y `envelope_prelaunch.json`. La evidencia T51 y su manifiesto de preparación permanecen intactos.

## Condiciones para interpretar el resultado posterior

Se requiere el smoke Torch del runner exitoso y la recuperación íntegra del productor, verificar que ninguna dependencia heredada cambió y que la selección ocurrió antes de toda generación, y volver a calcular métricas desde las predicciones privadas. Se compararán ambos objetivos por semilla y representación, con nuisance y todos los controles, sin seleccionar una semilla por resultado. Los efectos del ranking condicionado y las métricas del texto deben separarse; un cambio solo en ranking no prueba traducción fiel. Un éxito en CAL histórico tampoco autoriza promoción. No se ha abierto TEST ni se ha medido cámara.
