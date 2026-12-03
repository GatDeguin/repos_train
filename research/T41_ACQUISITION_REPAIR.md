# T41 — Recuperación de la tercera semilla tras HTTP 429

## Incidente observado

La ejecución 46997158478, commit de5ba5008ddb6d50e3a0e3e52343ec395dbb88a3, se detuvo antes de CAL y antes de entrenar la semilla 411204. Recuperó 3.885 de los 4.150 clips FIT previstos. Los 265 rechazos fueron HTTP 429; se concentraron en tres grabaciones (152, 85 y 28 clips). El artefacto conserva el fallo y no se cuenta como réplica entrenada.

No se reduce el mínimo predeclarado de 98% (4.067 clips), no se sustituyen fuentes y no se modifica la admisión histórica. Para integrar esta semilla con 411202 y 411203 se exige, además, identidad exacta de los datos realmente usados, prior, vocabulario, pares y ajustes científicos.

## Cambio operativo

- Un único transporte compartido regula todas las descargas, incluidas las anotaciones: máximo 6 solicitudes por segundo y 4 trabajadores.
- Se respeta la mayor espera comunicada por Retry-After o cabeceras de reinicio, incluida RateLimit t de Hugging Face. La pausa se comparte entre trabajadores.
- Máximo de seis intentos y una ventana de 900 segundos para esperas y reintentos por descarga. Una espera que excede el presupuesto provoca un fallo explícito; no se acorta para reintentar antes. El timeout de socket es de 45 segundos; la ventana no interrumpe de forma absoluta una lectura que siga entregando datos.
- Se elimina la multiplicación de reintentos entre acquire_one y train_data.get.
- Se mantienen HTTPS, límite de bytes, hash de origen, validación de dimensiones y reloj, normalización, admisión, modelos, semillas, entrenamiento y selección CAL.
- La política y las estadísticas de transporte se exportan en JSON separados del protocolo científico.

Quince pruebas con reloj y transporte simulados comprueban pausas, ritmo global, presupuesto, cabeceras y límites. El workflow exige las 36 pruebas de transporte, vistas y modelo sin omisiones antes de entrenar.

## Fuentes y revisión

- Intento fallido: https://github.com/GatDeguin/repos_train/actions/runs/46997158478
- Documento oficial de límites y cabeceras: https://huggingface.co/docs/hub/main/rate-limits
- Primera ejecución de dos semillas, independiente de esta reparación: https://github.com/GatDeguin/repos_train/actions/runs/46996035305

Esta reparación no convierte el experimento en una prueba ciega ni cambia su alcance: asociación débil con subtítulos en DEV reutilizado, sin adquisición ni evaluación de TEST.
