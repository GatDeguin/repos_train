# Reproducir las mediciones

La receta pública de la réplica de T116 está en [frozen_probe.py](../frozen_probe.py). La ejecución [47580640498](https://github.com/GatDeguin/repos_train/actions/runs/47580640498) fijó el código en `c2d78f5c9d9a22e100259b181d433558008c63a3`. Se usó un runner estándar Linux de un repositorio público con permisos de lectura. Cada evaluación local se ejecutó en un entorno dedicado. Las descargas de vídeo, anotaciones y pesos se conservan bajo control del propietario.

## Obra de Educ.ar

Desde la raíz del repositorio, estas órdenes reproducen la preparación en un directorio privado. Los comandos usan sintaxis de shell POSIX. `SLT_PRIV` representa una ruta privada elegida por quien realiza la reproducción.

```sh
umask 077
mkdir -p "$SLT_PRIV"
export T116_SOURCE="$PWD/research"
SLT_FID="$PWD/research/fidelidad"
python "$SLT_FID/referencias/replay_external_reference.py" "$SLT_PRIV/obra"
python "$SLT_FID/extract_educar.py" "$SLT_PRIV/obra/video.mp4" "$SLT_PRIV/obra/pose8.npz" --hz 8
python "$SLT_FID/extract_educar.py" "$SLT_PRIV/obra/video.mp4" "$SLT_PRIV/obra/pose30.npz" --hz 30
```

La reconstrucción de referencias usa Vosk 0.3.45, FFmpeg 7.1.5, Tesseract 5.5.0 y pdftotext 25.03.0. El script descarga los cuatro objetos originales, comprueba SHA-256 y reconstruye la referencia. El lector puede comprobar el SHA-256 del manifiesto en [el recibo](referencias/reference_replay_receipt.json). Para extraer las poses se usaron MediaPipe 0.10.21, OpenCV Contrib 4.10.0.84 y NumPy 1.26.4. El cambio de entorno se hace fuera del cliente estable. Las diferencias entre bibliotecas de inferencia o procesadores pueden afectar las poses.

## Elección de texto con T116

Usar el cliente del catálogo `tools/train_data.py` del mismo checkout. Para evaluar con la réplica privada guardada, extraer `checkpoint.npz` del ZIP privado en `$SLT_PRIV`. Sus matrices están identificadas en [replica_report.json](mediciones/replica_report.json). El emplear el checkpoint requiere NumPy y los módulos del proyecto con pose-format disponibles.

```sh
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python "$SLT_FID/lectura/evaluate_external.py" "$SLT_PRIV/obra/units_private.json" "$SLT_FID/lectura/locked_pairs.json" "$SLT_FID/lectura/locked_distinct.json" "$SLT_FID/mediciones/replica_report.json" "$SLT_PRIV/checkpoint.npz" "$PWD/tools/train_data.py" "$SLT_PRIV/obra/pose30.npz" "$SLT_PRIV/t116_pares.json"
python "$SLT_FID/lectura/external_factor_metrics.py" "$SLT_PRIV/obra/units_private.json" "$SLT_FID/lectura/locked_pairs.json" "$SLT_FID/lectura/locked_distinct.json" "$SLT_FID/mediciones/replica_report.json" "$SLT_PRIV/checkpoint.npz" "$PWD/tools/train_data.py" "$SLT_PRIV/obra/pose30.npz" "$SLT_PRIV/t116_factores.json"
```

Para reconstruir el checkpoint se parte del CSV oficial de anotaciones del catálogo, con SHA-256 `4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb`. La selección filtra TRAIN y comprueba la huella de las 550 entradas seleccionadas y 96 de referencia histórica, antes de la admisión por manos visibles. La reconstrucción en Actions usó NumPy 2.3.5, pose-format 0.10.0, SciPy 1.18.1 y tqdm 4.70.1.

```sh
mkdir -p "$SLT_PRIV/replica/cache"
python "$SLT_FID/lectura/private_replica.py" download "$SLT_PRIV/annotations.csv" "$PWD/tools/train_data.py" "$SLT_PRIV/replica"
python "$SLT_FID/lectura/private_replica.py" download "$SLT_PRIV/annotations.csv" "$PWD/tools/train_data.py" "$SLT_PRIV/replica" --historical
python "$SLT_FID/lectura/private_replica.py" fit "$SLT_PRIV/annotations.csv" "$PWD/tools/train_data.py" "$SLT_PRIV/replica"
```

## Generación libre y auditoría de hechos

La [receta del decodificador](generacion/REPRODUCIR_T52.md) identifica por hash los paquetes privados de T52, T73D, T83 y T102 que se requieren para cada medición. `evaluar_educar_T52.py` recibe la geometría de 8 Hz y las 29 unidades de la obra. El banco de LSA-T usa poses H543 completas. Los 57 puntos preprocesados de T116 no contienen toda la información requerida por T52.

El archivo privado `educar_outputs.private.json` de esa ejecución permite reproducir los conteos de la revisión enmascarada de ocho hechos mediante `python factual_review.py RUTA_AL_ARCHIVO`. Cada combinación única de enunciado e hipótesis se identificó por huella antes de revelar cuál era el modelo. El código comprueba las huellas y reúne los dictámenes registrados. Los JSON de incertidumbre indican qué sucede con las diferencias de WER al retirar una grabación o una página.

Para el preflight separado de T123, usar `lectura/preflight_T123.py` con el módulo `research/t123_clip_first_transfer.py` del commit reparado `f22e1815627cc45f9ce5a7e0bb2037dfc70a8205` disponible en PYTHONPATH, y pasar el CSV de anotaciones y el directorio privado de salida. La selección se comprueba antes de leer las poses.

## Integridad

Las huellas de los archivos añadidos al paquete de reproducción figuran en `SHA256SUMS`. Las actas previas y el registro de la ejecución de Actions se fijaron en commits anteriores de la misma rama. Los registros privados que acreditan los pesos completos de T52 y las matrices de la réplica T116 se entregan por separado al propietario.
