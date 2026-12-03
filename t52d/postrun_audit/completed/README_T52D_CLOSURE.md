# T52D: cierre de cobertura de fuentes FIT

Ejecución real: [47043853126](https://github.com/GatDeguin/repos_train/actions/runs/47043853126),
job [144038613933](https://github.com/GatDeguin/repos_train/actions/runs/47043853126/job/144038613933).
Productor `ac2b5bd6bcd74d4e75cb393306bd99bd978fb938`; árbol `5414508d1a02b2647505f71b3577a6bf9e41903e`.

## Resultado medido

- 612/612 recibos en el orden fijado; 612 cuerpos completos recibidos.
- 612/612 fuentes decodificadas y concordantes con frames/FPS de catálogo.
- 3,688,804,836 bytes de fuente; 423,585 frames decodificados.
- 11 clips sin manos observadas; se conservaron en el denominador.
- Pared 344.2207s; CPU 38.397173s; RSS máximo 180,858,880 bytes.
- 612 intentos; 0 reintentos.
- Conclusión GitHub: run `success`, job `success`.

Se verificaron los hashes de protocol, receipts, transport y summary reconstruidos
como JSON canónico UTF-8 con newline, sus denominadores, catálogo y helpers fijados.
La comprobación local valida recibos y consistencia; las arrays originales fueron
comprobadas por el decoder real en el runner y luego descartadas. No se reabrieron.

## Cobertura acumulada y límites

El ledger conocido pasa de 5531 a
6143/6.747 recibos TRAIN. Dentro del FIT
que excluye las seis grabaciones CAL hay 5949/5.949
recibos conocidos; faltan 0.
Quedan 604 fuentes TRAIN sin recibo
en CAL, fuera de esta adquisición.

Esto no acredita una historia completa, nuevas identidades de señante, nuevas
admisiones de entrenamiento ni una reserva ciega. Los 4209
clips de entrenamiento conocidos históricamente no cambian por esta tarea.
DEV/TEST permanecieron fuera de las descargas y no se pidió el CSV de captions.

Los archivos y arrays son **NO persistentes**. La eliminación del directorio
privado y las limpiezas individuales están registradas. La lista de artifacts de
esta ejecución está vacía. Los recibos no son un cache reutilizable.

El contador cargó 3,688,804,836 bytes de reads finales,
incluyendo 0 bytes reservados por reads fallidos.
Reconcilia éxitos con bytes reales y queda dentro de8.000.000.000. No mide tráfico
total de red: excluye cabeceras/TLS y cuerpos internos de redirects/errores.

**No se entrenó ni evaluó un modelo y no se midió mejora semántica.** La evidencia
habilita decidir una futura adquisición con persistencia autorizada y un objetivo
de aprendizaje definido; no demuestra traducción fiel ni cámara en tiempo real.

## Evidencia

Log SHA256: `a22d9bcc46213dde75badfce1dd82e0eb01efa3f3817069d0cc6af4799f02acc`.
Recibos SHA256: `73101b4f82695a93fab9eadd1c184bd84db8f8d49841a8d07b9ee4ba4d0f4e42`.
Resumen SHA256: `b18e63f32e43b1e6f3c67495676fee42fa9917b34054a467b26d06315ad1cd03`.
El manifiesto AUDIT_OUTPUT_SHA256SUMS.json cubre los archivos reconstruidos y
reportes. El auditor y su contrato fueron fijados antes de abrir este log.
