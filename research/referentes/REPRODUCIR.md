# Reproducir las mediciones de referentes y cantidades

La ejecución fue en CPU y Linux, con entornos de investigación Python 3.12. La entrega estable para Windows UTF-8 y Python 3.14 y el candidato RGB se identifican en el [registro de los modelos y su recuperación](../numerales/baselines/README.md). Las cuatro animaciones que constituirían la confirmación carecen de mediciones. Los comandos siguientes sólo consultan medios de ajuste y desarrollo.

Desde la raíz de la rama, asignar R a la ruta absoluta de research/referentes, N a research/numerales, F a research/fidelidad, y P a un directorio privado de trabajo. El entorno de visión usa numpy 1.26.4, opencv-contrib-python 4.10.0.84 y mediapipe 0.10.21. El entorno del modelo necesita onnxruntime 1.23.2 y onnx 1.20.0, además de SciPy. La receta previa identifica la revisión de T116, su cliente de datos, los archivos congelados de T52 y los entornos separados para métricas y BERTScore. [Recuperación de los modelos](../fidelidad/REPRODUCIR.md) · [Adquisición de numerales y concordancia](../numerales/REPRODUCIR.md)

## Cantidad en una expresión con unidad de tiempo

Los hashes de las dos animaciones y el resultado completo de los contrastes se verifican automáticamente. Con el flujo de la rama en Ubuntu 24.04 se reconstruyeron las plantillas de las dos fuentes y se compararon todos los rankings y todos los controles de las tres reglas de decisión. La primera ejecución contra el dominio en vivo falló; la segunda recuperó los archivos originales del CDN enlazado desde el HTML histórico de la institución. [Flujo verificado](../../.github/workflows/fuentes-referentes-lsa.yml) · [Ejecución 47586796446](https://github.com/GatDeguin/repos_train/actions/runs/47586796446)

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$N"
mkdir -p "$P"
python "$R/catalogo_uncuyo.py" "$P/indices.json" --resumen "$P/portada.json"
python "$N/referencias_numericas/adquirir.py" "$P/base"
python "$N/extract.py" "$P/base/fit" "$P/pose_a"
python "$N/extract.py" "$P/base/val" "$P/pose_b" --front-panel
python "$R/composicion/repetir.py" "$P/horas" "$P/pose_a" "$P/pose_b"
python "$R/composicion/seguimiento.py" "$P/horas" "$P/seguimiento" "$P/observabilidad.json"
python "$R/composicion/lector.py" "$P/pose_a" "$P/pose_b" "$P/seguimiento" "$P/nueva_extraccion.json" --contexts horas
```

El ensayo de generación T52 toma las imágenes originales a 15 Hz, normaliza por los hombros y entrega al modelo 48 posiciones por clip. Ambos modelos puntúan diez frases con la misma unidad y generan por separado una frase libre. WER y CER cuentan ediciones contra las formas editoriales en español. El contador de hechos registra número y unidad y la aparición de una negación léxica. Los resultados de siete controles y el BERTScore usan la receta de T52. Las predicciones son privadas.

```bash
export PYTHONPATH="$T52_RUNTIME:$N/baselines/code"
"$PY_VISION" "$R/composicion/traduccion_horas.py" extract "$P/horas" "$P/h543_horas" "$P/h543_horas.json"
"$PY_METRICAS" "$R/composicion/traduccion_horas.py" score "$P/h543_horas" "$T52_WEIGHTS" "$P/espanol_horas.json" "$P/frases_privadas.json"
"$PY_BERT" "$N/baselines/code/bert_T52.py" "$BERT_WEIGHTS" "$P/bert_horas.json" "$P/frases_privadas.json"
```

El comparador de 64 clases necesita los dos ZIP históricos y sus carpetas extraídas en ARCHIVOS_V62. Se usó el entorno de visión V6.2 con MediaPipe 0.10.32, PyTorch y safetensors. El primer comando usa la lectura de video original y el segundo entrega el tiempo de presentación de cada imagen al extractor de la base. Para T116 se usa la réplica archivada del checkpoint y el directorio de código de las rondas históricas.

```bash
"$PY_V62" "$R/composicion/estable_horas.py" "$P/horas" "$ARCHIVOS_V62" "$P/v62_nativo" "$P/v62_horas.json"
"$PY_V62" "$R/composicion/estable_horas.py" "$P/horas" "$ARCHIVOS_V62" "$P/v62_tiempos" "$P/v62_tiempos.json" --tiempos-gif
PYTHONPATH="$F/lectura:$PROYECTO_T116/tools:$PROYECTO_T116/research" "$PY_T116" "$R/composicion/factores_horas.py" "$P/h543_horas" "$CHECKPOINT_T116" "$P/t116_horas.json"
```

La [comparación con SLI y SIGNALIS](composicion/referencias/README.md) documenta el muestreo y las versiones originales. El [ensayo con recortes RGB](composicion/rgb/README.md) reproduce DINOv2 sobre los mismos originales.

## Persona y número en secuencias de LSA-T

Usar la copia versionada de annotations.csv con SHA-256 4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb. Preparar el manifiesto privado de pares de concordancia con la receta de la ronda anterior. El cliente necesita su directorio original de catálogos y los archivos Python de T105–T116. T52_RUNTIME contiene tokenizer.py, run.py, visual.py, net_numpy.py y obra_pose.py. Poner las dependencias de los entornos correspondientes en la ruta de búsqueda, incluidas pose-format 0.10.0 y SciPy para las poses de LSA-T. El script de adquisición valida la identidad Git de cada video del diccionario. El programa de poses sólo busca archivos para ajuste y desarrollo.

```bash
python "$R/encoder/acquire.py" "$P/sli"
export PYTHONPATH="$P/sli:$R/encoder:$T52_RUNTIME:$PROYECTO_T116/research:$PROYECTO_T116/tools"
python "$R/split.py" "$ANOTACIONES" "$P/pares.json" "$F/lectura" "$P/particion_privada.json" "$P/particion.json"
python "$R/poses.py" "$P/particion_privada.json" "$P/poses" "$P/recibos.json"
python "$R/acquire.py" "$P/handup" "$P/entradas.json"
"$PY_VISION" "$R/manos_fuente.py" "$P/entradas.json" "$P/handup" "$P/dic_pose" "$P/recibo_dic.json"
python "$R/sonda.py" "$P/sli/sli-sentences-phone-v1.onnx" "$P/particion_privada.json" "$P/poses" "$P/entradas.json" "$P/dic_pose" "$P/replica.json"
python "$R/verificar.py" --repeticion-sonda "$P/replica.json"
```

La comprobación compara los resultados de todas las condiciones, clases, grabaciones y las huellas de los pesos ajustados. Las diferencias de tiempo y memoria entre equipos son esperables. Los hashes de pesos de coma flotante se comprobaron localmente con la misma biblioteca numérica. Para una reconstrucción en otra plataforma se deben informar las diferencias numéricas si aparecen.

## Otras pruebas con datos reales

- [Historial, pesos y comparación T1–T3](t1/README.md)
- [Transferencia de conceptos y reproducción por prefijos](encoder/README.md)
- [Calibración con el referente presente y ausente](calibracion/README.md)
- [Pronombres en los decodificadores congelados](comparadores/README.md)
- [Número de sustantivos en fotografías y video](sustantivos/README.md)
- [Expresiones temporales, saludos y negación](contrastes/LEEME.md)

Para comprobar el contenido publicado desde esta carpeta, ejecutar `sha256sum -c MANIFIESTO_SHA256`. El índice excluye únicamente su propia huella y archivos temporales de Python.
