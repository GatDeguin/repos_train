# T50D: cierre de adquisición y estado acumulativo de datos

**T50D completó 233/233 fuentes reales y sus recibos se reconstruyeron con hashes idénticos a los del productor.** Fue una recuperación de transporte. No entrenó modelos, no midió mejora semántica y eliminó los binarios temporales al terminar. [Run verificado](https://github.com/GatDeguin/repos_train/actions/runs/47031100934), [job y logs](https://github.com/GatDeguin/repos_train/actions/runs/47031100934/job/143995877262), [commit productor](https://github.com/GatDeguin/repos_train/commit/d9f11979c95280b668dda36ff0a34568ab46a8a7).

## Resultado medido

| Medida | Resultado |
|---|---:|
| Fuentes previstas / recibidas / decodificadas y concordantes | 233 / 233 / 233 |
| Fuentes únicas por SHA256 | 233 |
| Bytes y frames de fuente | 476.112.589 bytes; 54.420 frames |
| Tiempo de adquisición, validación y limpieza | 116,237118 s |
| CPU / pico RSS del proceso | 4,944486 s / 96.735.232 bytes |
| Solicitudes / reintentos | 233 / 0 |
| Clips sin manos observadas | 1 / 233, conservado en el denominador |

No se aplicó un umbral de calidad para excluir fuentes. Un recibo prueba recepción e identidad de bytes, junto con la validación declarada; **no equivale a admisión de entrenamiento ni a una caché disponible hoy**. Los arrays se validaron en el runner. El replay local verificó los recibos, su coherencia y sus hashes, sin volver a abrir los arrays eliminados. Los tiempos anteriores son de adquisición, no de inferencia o cámara.

## Estado acumulativo LSA-T

La revisión fijada contiene 6.747 clips TRAIN en 51 grabaciones, 898 DEV en 8 y **814 TEST en 5**. El inventario FIT potencial excluye íntegramente las seis grabaciones CAL: 5.949 clips FIT y 798 clips dentro de esas grabaciones CAL.

| Recibos históricos conocidos | Antes de T50D | Después de T50D |
|---|---:|---:|
| TRAIN con recibo de fuente | 5.298 | **5.531** |
| TRAIN sin recibo en la unión auditada | 1.449 | 1.216 |
| FIT sin recibo, preservando CAL | 845 | **612** |
| Antiguos 281 errores HTTP 429 de T31 con recibo por alguna vía | 48 | **281** |

Las 4.209 admisiones FIT históricas conocidas permanecen iguales por efecto de T50D. El historial es una cota inferior, no un inventario de arrays persistidos. Las 51 grabaciones TRAIN ya tienen exposición conocida; no queda una grabación TRAIN nueva en este catálogo auditado. Los campos de señante están vacíos en las 8.459 filas: no se atribuyen identidades ni nuevos señantes.

## Reserva TEST y acceso al CSV

T50D usó el catálogo sin captions y solicitó solo las 233 fuentes TRAIN; **no descargó el CSV global de anotaciones**. T51 sí descarga y parsea ese CSV completo fijado por hash; su lector materializa filas de todas las particiones antes del filtro. El código permite únicamente los targets de 4.150 FIT y 144 CAL históricos para fitting, selección, generación y métricas. No solicita geometría ni recibos DEV/TEST. Esta distinción está documentada en el [productor T51](https://github.com/GatDeguin/repos_train/blob/e5b82fc3a8f65728b4c029cc2554be23a82adb0a/tools/t51_direct_translation.py).

Por tanto, los 814 clips TEST siguen excluidos del fitting y de la selección/acceso geométrico de estos trabajos; **no se afirma que T51 jamás lea sus bytes de texto ni que exista ceguera histórica absoluta**. CAL es histórico y participa en la selección; no es un banco ciego. Este cierre no comunica resultados de la ejecución T51.

## LSA64: respaldo privado conservado

Se comprobó exclusivamente el SHA256 del archivo `LSA64_V62_RGB_3200_privado.zip`: **32.684.750 bytes**, identidad coincidente con el respaldo consolidado de 3.200 muestras. No se abrieron entradas del ZIP ni arrays TEST. La comprobación confirma el archivo local; no constituye una nueva operación de persistencia remota.

```text
27cb2e8033f61816a41f110967808b1418a594516895e60932b0e6bafd7dc3b2
```

## Próxima intervención independiente de datos

**La decisión queda pendiente del cierre T51; 16 Hz no es un siguiente ataque automático.** El diagnóstico de muestreo mide 1.446/4.150 FIT y 49/144 CAL por debajo de 5 Hz únicos al fijar 48 posiciones. Es un límite temporal medido, sin prueba de daño semántico. El antecedente T41 preservado, semilla 411204, obtuvo 35/119 pares estrictos con physical16 frente a 36/119 con fixed48 y consumió 2,72 veces más tiempo de ajuste visual. Su control invertido llegó a 40/119. La [revisión agregada T41](T41_CADENCE_AGGREGATE_REVIEW.md) documenta por qué no corresponde repetirlo sin una hipótesis nueva.

Si los resultados T51 justifican investigar ese cuello de botella, se podrá proponer longitud variable con cadencia física y máscara temporal para el objetivo distinto de generación ordenada, manteniendo comparadores y controles emparejados. No se implementó ese componente ni T52.

Se congeló `NEXT_FIT_612_METADATA_MANIFEST.json` sin adquirir fuentes ni entrenar. Sus **612 IDs no se solapan** con los 4.150 FIT + 144 CAL de T51 ni con el plan FIT elegible T31. Pertenecen a 43 grabaciones ya conocidas y suman 423.585 frames de metadatos:

| Duración nativa calculada como n_frames/fps | Clips |
|---|---:|
| Más de 20 segundos | **510** |
| Entre 1,3 y 20 segundos | 96 |
| Menos de 1,3 segundos | 6 |

**El 83,33 % de la brecha restante corresponde a clips largos.** El manifiesto prepara una ampliación futura que requerirá tiempos/máscaras explícitos y persistencia privada verificada antes de declararla reutilizable. Los otros 96 clips tienen duración compatible con la regla anterior; sin consultar sus captions, no se atribuye aquí una causa textual de exclusión.

El manifiesto no es una reserva nueva, no identifica señantes y no garantiza mejora semántica. Su preparación no decide una adquisición posterior: se elegirá la intervención con los resultados T51. No se ejecutó adquisición adicional ni se repitieron descargas.

## Integridad y reproducción

El [resumen JSON](T50D_DATA_STATE.json) contiene únicamente metadatos, métricas y hashes; no incluye captions, referencias lingüísticas, predicciones ni coordenadas. `build_public_data_state.py` reproduce el resumen y el manifiesto desde los archivos auditados. Los hashes completos de fuentes, catálogo, anotación, logs y productores están en ese JSON.

| Evidencia | SHA256 |
|---|---|
| Recibos T50D | `3225ead5736e15031751f1fc024f4baa498dad4918cc5cd919ecf40157242825` |
| Resumen del productor T50D | `a93e9a65edad9d2383f24a840697ff694e9e53c0276b4daba7bdf11fd5e1861b` |
| Auditoría del cierre T50D | `fd4b3166cd5351c866fd27c9af99d8a7fa0062054fbb933e7a2e3574bce58c70` |
| Script de replay del cierre | `71cc672986168b622b9f0144369e563650c570f88d7972e4d8dd9d2dbc61e469` |
| Catálogo versionado | `7c31b6ad5ee653caed1a221e26af16782eae6b4526ef6dfda1b2b1c285d53adc` |
| Próximo manifiesto de 612 IDs | `498fa20d562e224e24e9449dfc0e029d13914428e1e7e6b74e202e113cd957fb` |
