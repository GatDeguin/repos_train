# T52D: distribución y límites antes de adquirir

Esta revisión usó únicamente el manifiesto612, catálogo versionado, recibos y
resumen T50D, más código del decoder y transporte. No hubo red, apertura de
fuentes, arrays, anotaciones textuales ni entrenamiento. Se reproduce con
`python t52d/preflight/analyze_bounds.py`; los inputs y fuentes tienen hashes
en `bounds_analysis.json`.

Los612 IDs coinciden con la metadata del catálogo y son TRAIN. Suman423.585
frames en43 grabaciones; el máximo es2.695 frames,89,833 segundos. Hay510 clips
de más de20 segundos,96 intermedios y6 inferiores a1,3 segundos. Ninguno se
excluye por duración o calidad. El manifiesto declara cero solapamiento con
T51 FIT/CAL y DEV/TEST; esta auditoría además verificó cero solapamiento con
los233 recibos T50D. La historia sigue incompleta y no se declara reserva ciega.

En los233 archivos medidos por T50D, de tres grabaciones, la relación exacta es
`bytes = 14.213 + 8.688 × frames`, sin ningún residual.8.688 coincide con543
puntos ×4 valores float32 (xyz y confianza). Extrapolar esta relación al
manifiesto proyecta **3.688.804.836 bytes,3,435 GiB**, con un máximo de
**23.428.373 bytes,22,343 MiB**. El catálogo no contiene Content-Length: esos
bytes de las612 fuentes todavía **no son observaciones**.

Un techo de **32 MiB por fuente** deja43,2% de margen sobre la mayor proyección.
También puede usarse un límite por fila de
`max(1 MiB, ceil(1,25 × proyección /64 KiB) ×64 KiB)`, con techo32 MiB:
los612 límites suman4,332 GiB y el mayor es27,938 MiB. Son presupuestos de
recursos, no criterios para admitir calidad visual. Un exceso debe conservar
un recibo explícito y el denominador612; no se sustituye por un array vacío.

El helper paced limita cada cuerpo leído a`limit+1`, pero no suma los bytes
parciales de reintentos fallidos. Con cuatro intentos por fuente, los límites
por fila anteriores permiten hasta17,327 GiB de cuerpos en el caso extremo.
El presupuesto global elegido por parent, **8.000.000.000 bytes**, se aplica a
las lecturas medidas de **cuerpos finales de fuente**, incluidos parciales y
reintentos. No constituye una cota del tráfico total: excluye cuerpos de
redirección/error gestionados internamente por urllib, cabeceras HTTP y
overhead TLS. Sumar solo bytes de recibos exitosos tampoco contabilizaría
lecturas medidas parciales o fallidas. El wrapper reserva presupuesto antes
de cada lectura de hasta 1 MiB; cada lectura exitosa reconcilia la reserva con
los bytes realmente devueltos, y un error conserva la reserva. Por eso no se
cargan 32 MiB por cada una de las 612 fuentes exitosas. La implementación del
wrapper está a cargo de parent; esta auditoría delimita su contrato.

Con dos workers y máximo2 solicitudes/s, el inicio de la última solicitud
sin retries no puede ocurrir antes de305,5 segundos. La duración real depende
del transporte y decode. Un presupuesto de inicio de nuevas tareas de20
minutos, más el máximo180 segundos restante de tareas ya iniciadas y margen de
cleanup, cabe conceptualmente en un timeout de workflow de30 minutos; esto
no promete completar612. El costo CPU lineal extrapolado de T50D sería unos38
segundos, pero no es una medida ni garantía para las fuentes más largas.

Las arrays de salida tienen9.774 bytes lógicos/frame; las vistas de cara del
decoder retienen buffers completos, por lo que el backing de salida se estima
en11.124 bytes/frame. Dos fuentes máximas retendrían unos60 MB de esos buffers,
más hasta64 MiB de cuerpos raw y los temporales de Pose.read, NumPy y hashes.
Una reserva conservadora de2 GiB de memoria deja margen, **sin constituir una
medición ni un límite ya ejecutado en esta auditoría**. Parent eligió aplicar
`RLIMIT_AS=2 GiB` en Linux y OMP/BLAS1: el límite corresponde a espacio de
direcciones virtuales, no a RSS, y su código sigue pendiente de revisión.
Un byte bound no garantiza por sí solo
la memoria ante cabeceras internas malformadas; un límite duro requiere
prevalidación de dimensiones/frames o límite de memoria del proceso.

Debe liberarse cada raw/decoded tras su recibo y borrar su archivo temporal
en`finally`. Así los .pose simultáneos quedan acotados a dos fuentes, en lugar
de acumular los3,7 GB hasta el final como hacía T50D. Ningún array, corpus o
cache se considera persistido. Estos recibos mejorarían cobertura y
trazabilidad de datos, **no la fidelidad semántica del modelo**.
