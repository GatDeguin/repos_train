# Reproducir la ejecución
Las comparaciones se ejecutaron en Linux CPU con Python 3.12.16, manteniendo separada la base de producción V6.2 para Windows UTF-8/Python 3.14. Los archivos del repositorio contienen código, etiquetas públicas de catálogos y mediciones. Los medios y checkpoints se adquieren en un directorio privado. No se necesita cámara para repetir estas mediciones en videos grabados.

## Numerales y transferencia léxica

Trabajar desde esta carpeta. Crear un entorno Python 3.12 que incluya numpy 1.26.4, opencv-contrib-python 4.10.0.84, MediaPipe 0.10.21 y scipy, y disponer de Node para la referencia externa. La reproducción en GitHub Actions instala las tres dependencias estrictamente necesarias para la prueba primaria en un runner público estándar. Se verificaron los 20 hashes de medios y todos los rankings, abstenciones y controles de ambos prototipos. [Ejecución 47584575570](https://github.com/GatDeguin/repos_train/actions/runs/47584575570)

```bash
python referencias_numericas/adquirir.py "$PRIVADO" --lex
python extract.py "$PRIVADO/fit" "$PRIVADO/pose_fit"
python extract.py "$PRIVADO/val" "$PRIVADO/pose_val"
python score.py "$PRIVADO/pose_fit" "$PRIVADO/pose_val" "$PRIVADO/full.json"
python comprobar_reproduccion.py "$PRIVADO/full.json" full.json
python extract.py "$PRIVADO/val" "$PRIVADO/pose_frontal" --front-panel
python score.py "$PRIVADO/pose_fit" "$PRIVADO/pose_frontal" "$PRIVADO/front.json"
python lex_extract.py lex_split.json "$PRIVADO/lex" "$PRIVADO/lex_pose" --splits alignment development
OPENBLAS_NUM_THREADS=1 python lex_score.py lex_split.json "$PRIVADO/lex_pose" "$PRIVADO/lex_result.json" --split development --exclude sign_171 sign_175 sign_178 sign_246 sign_166 sign_464
```

El manifiesto lex_split.json fija etiquetas, miembros de archivo, commit, objetos Git y asignaciones. lex_manifest.py regenera el manifiesto a partir del ZIP argentino y del catálogo y árbol Git en el commit de HandUp. Los 30 pares de reserva se identificaron por metadatos. Las rutas y los hashes de las 36 parejas consultadas se conservan en procedencia/abiertos.json. [Procedencia](procedencia/README.md) · [Referencia SIGNALIS](referencias_numericas/README.md) · [V6.2, RGB y T52](baselines/README.md)

## Sonda de concordancia continua

Usar la revisión fuente de T116 reproducida en la ejecución previa y el cliente de catálogo en esa revisión, junto con la réplica privada del checkpoint T116. La variable T116_SOURCE debe identificar los archivos Python históricos con las funciones correspondientes a las rondas T105 a T116. La carpeta del cliente debe incluir su diseño original con docs/catalog y sus versiones de metadatos. El entorno de evaluación necesita numpy, scipy y pose-format 0.10.0. El código de replay.py está en la carpeta lectura del registro anterior. La versión de annotations.csv usada tiene SHA-256 4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb. [Receta y recuperación del entorno T116](../fidelidad/REPRODUCIR.md) · [Réplica previa verificada](../fidelidad/lectura/private_replica.py)

```bash
export OPENBLAS_NUM_THREADS=1
export T116_SOURCE="$PROYECTO_T116/research"
export PYTHONPATH="$T116_SOURCE:$PROYECTO_T116/tools"
python concordancia/split.py "$ANOTACIONES" ../fidelidad/lectura "$PRIVADO/pares.json" "$PRIVADO/split.json"
python concordancia/acquire.py "$PRIVADO/pares.json" "$PRIVADO/poses" "$PRIVADO/recepciones.json"
python concordancia/model.py "$PRIVADO/pares.json" "$PRIVADO/poses" "$ANOTACIONES" "$PESOS_T116" "$PRIVADO/concordancia.json"
```

Para reproducir la sensibilidad posterior, copiar el directorio de poses a un directorio separado. Pasar esa copia al programa inspeccion_fuente.py y volver a evaluar con ella. La evaluación principal conserva el límite histórico de lectura y su huella previa. Los campos de tiempo y memoria varían entre equipos.

```bash
cp -r "$PRIVADO/poses" "$PRIVADO/poses_recuperadas"
python concordancia/inspeccion_fuente.py "$PRIVADO/pares.json" "$PRIVADO/recepciones.json" "$PRIVADO/fuente_grande.json" --recovered-cache "$PRIVADO/poses_recuperadas"
python concordancia/model.py "$PRIVADO/pares.json" "$PRIVADO/poses_recuperadas" "$ANOTACIONES" "$PESOS_T116" "$PRIVADO/sensibilidad.json"
```

El experimento con cuatro pasajes anotados desde LSA tiene una receta propia para el registro espacial de las fotos del artículo, los cortes temporales, los controles, el recorte del señante y la representación del español. [Receta y decisiones sobre el plural](plural/LEEME.md)
