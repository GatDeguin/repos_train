# T41 — Cierre de la primera comparación temporal

**Tres semillas, doce ajustes; no se demuestra una mejora estable de 16 Hz frente a 48 cuadros.** La integración pasó la auditoría independiente: mismo FIT de 4.150 clips (4.138 con etiquetas del vocabulario), 369 pares auxiliares, CAL de 72 pares, DEV de 119 pares / 238 clips, siete grabaciones, prior y configuración compatibles. TEST no se adquirió ni evaluó.

## Resultado principal

| Semilla | 48 cuadros | 16 Hz | Diferencia |
|---|---:|---:|---:|
| 411202 | 27/119 | 26/119 | −1 |
| 411203 | 34/119 | 44/119 | +10 |
| 411204 | 36/119 | 35/119 | −1 |

Media: +2,67 pares. Diferencia macro por grabación: +2,196 puntos porcentuales; bootstrap descriptivo del 95% [−3,911; +8,051]. Las semillas se promedian dentro de cada grabación; no se tratan como datos independientes. DEV ya fue usado en experimentos anteriores.

## Lectura con controles

- La ventaja estricta media frente al control entrenado sin coordenadas aumenta de 6 a 15,33 pares, pero el modelo gana 2,67 y el control pierde 6,67. La caída del control explica aproximadamente el 71% del aumento del margen.
- Top-1 filtrado: 40→37, 35→29 y 35→32. Empeora en las tres semillas.
- A 16 Hz, top-1 bruto medio 116,67/238 y top-5 bruto 429,67/1.190; frecuencia sola obtiene 127 y 460.
- La media estricta con secuencia invertida a 16 Hz es 36, frente a 35 con secuencia original. La inversión no es una negación lingüística universal.
- Hay aporte visual frente al control entrenado en strict y top-5 filtrado, pero no superioridad estable de 16 Hz sobre 48 cuadros ni validación de traducción libre.
- Costo visual: 2,45–2,72 veces más tiempo de ajuste; factor agregado 2,60. Cuadros válidos procesados: aproximadamente 2,84 veces más.

No se selecciona una semilla por DEV ni se promueve un modelo operativo a partir de estos resultados. La prueba usa 16 Hz; no incluye un brazo de 30 Hz. El vocabulario filtrado es una regla de frecuencia y presencia entre grabaciones, no una certificación semántica.

## Ejecuciones y evidencia

| Uso | Run | Commit productor | Artefacto |
|---|---|---|---|
| Semillas 411202 y 411203 | [46996035305](https://github.com/GatDeguin/repos_train/actions/runs/46996035305) | `88c5b3632e52af2d287e9cb6819578bb5dfc656e` | [15670114468](https://github.com/GatDeguin/repos_train/actions/runs/46996035305/artifacts/15670114468) |
| Semilla 411204 | [47000420051](https://github.com/GatDeguin/repos_train/actions/runs/47000420051) | `7bea9be17ebe85f866963f5a0d66eea84c6632dd` | [15672840192](https://github.com/GatDeguin/repos_train/actions/runs/47000420051/artifacts/15672840192) |

SHA-256 de los ZIP originales:

- Dos semillas: `d3b7810efcdf03f21df35241297396f31a6eac972a345ec168ce7a4ce1919f28`.
- Tercera semilla: `e525d1906dc0d27877e189661e44a0cb592a84194ea8424b8abaff6cfb28fc05`.

El primer intento de la tercera semilla, [46997158478](https://github.com/GatDeguin/repos_train/actions/runs/46997158478), se detuvo antes de entrenar por 265 errores HTTP 429. La reparación conservó las cohortes y el umbral de recuperación. El intento final registró 4.533 descargas exitosas, sin reintentos ni errores HTTP, con ritmo de seis solicitudes por segundo y cuatro trabajadores. Se conserva el incidente sin contarlo como entrenamiento.

## Código consolidado

La rama `lsat-t41-consolidated` reúne el transporte reparado, modelo, vistas, pruebas, auditoría, análisis y gráfico. Los commits productores anteriores conservan la procedencia exacta. Los workflows mantienen sus filtros de ramas experimentales; publicar este cierre no inicia nuevos ajustes.

- `tools/verify_t41_artifact.py`: integridad, identidad, selección CAL registrada y aritmética; no reinferencia desde pesos.
- `tools/summarize_t41_results.py`: comparación por semillas y siete grabaciones, con denominadores y estimandos explícitos.
- `tools/plot_t41_results.py`: PNG/SVG desde el agregado verificado.
- `tools/inspect_t41_top1.py`: diagnóstico posterior de la concentración léxica, sin alterar modelos ni selección.
- `tools/build_t41_report.py`: formato del informe de este estudio exacto.

Las auditorías y estadísticas se publicaron en `b18ce98985e2a6f416a539958bda1e49ba07f4a7` antes de inspeccionar DEV de T41. Las correcciones posteriores del gráfico sólo separan etiquetas y leyendas. El diagnóstico de concentración top-1 se declara posterior.

El informe completo, agregados, verificaciones, gráficos y pesos quedan reunidos en el paquete entregado de evidencia. No incluye poses fuente, videos, captions completos ni caché privado. [T42](T42_REFERENCE_DESIGN_DRAFT.md) permanece como diseño no ejecutado ni congelado; el siguiente paso definido es medir throughput y memoria usando FIT.
