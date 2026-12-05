# Comparadores históricos de SLT–LSA

La primera comparación evalúa si T52 recupera el numeral o la entrada léxica que una persona señala. La segunda evalúa V6.2 y el candidato RGB al pasar de una grabación histórica a otra demostración del mismo concepto. Las colecciones aportan el nombre del concepto para el clip entero. La identidad de las personas entre fuentes queda sin verificar.

| Fuente y tarea | Base | Top-1 / 3 / 5 | Denominador | Cobertura |
|---|---|---|---:|---:|
| Numerales HandUp, diez opciones | T52 511203 / 511204 | 1 / 3 / 5 y 0 / 3 / 5 | 10 | 10/10 forzada |
| Léxico HandUp, catorce opciones | T52 511203 / 511204 | 1 / 2 / 4 y 1 / 2 / 5 | 14 | 14/14 forzada |
| Léxico HandUp, IDs del panel de ajuste | V6.2 / candidato RGB | 7 / 8 / 8 y 7 / 8 / 9 | 10 del vocabulario | 9/10 |
| Léxico Sueñaletras, mismos conceptos | V6.2 / candidato RGB | 1 / 1 / 1 y 1 / 3 / 4 | 10 del vocabulario | 10/10 |

La generación libre de ambos T52 conservó el valor en 0/10 numerales y emitió el nombre esperado en 0/14 entradas léxicas monovista. Ambos reconocedores RGB emitieron una de sus 64 etiquetas en los cuatro conceptos adicionales fuera de su vocabulario, en ambas fuentes. «Hombre» en HandUp produjo una abstención por duración inferior a 12 cuadros después del remuestreo. En los diez conceptos compatibles de Sueñaletras, el control estático obtuvo 4/10 Top-1 con ambas versiones, por encima del 1/10 original.

Los diez clips HandUp compatibles coincidieron por CRC32 y tamaño con los miembros del archivo oficial LSA64 recortado de la clase respectiva, señante 001, repetición 001. Esos IDs figuran en los dos paneles históricos de ajuste. El script original de adaptación V6.2 incluye los señantes 1 y 4 del panel RGB y el candidato RGB incorpora ese panel. La admisión efectiva de cada secuencia a una rama depende de la cobertura anatómica. En los 14 pares de desarrollo, la demostración A difiere visualmente de la grabación B. Se preservó la reserva de 30 conceptos.

## Métricas

- Las clasificaciones forzadas T52 comparan las mismas alternativas para todos los videos mediante la media de log-probabilidad de los subtokens incluido EOS. La cobertura forzada incluye las entradas vacías. La generación libre se mide por separado.
- Cada grupo tiene una grabación por concepto y fuente. **El macro-F1 se promedia sobre las clases de referencia del grupo**. El ranking RGB se calcula sobre las 64 salidas del modelo. En las diez clases compatibles, el macro-F1 original es 0,700 / 0,700 en HandUp y 0,040 / 0,0667 en Sueñaletras. El JSON da también el macro-F1 sobre los catorce conceptos, incluidos los cuatro fuera de inventario. En T52 forzado el promedio se calcula sobre 10 o 14 alternativas según el banco.
- Los JSON aportan cobertura, abstenciones, precisión condicional, resultados por concepto, controles y recursos. Las latencias de decodificación excluyen extracción. Los tiempos de extracción se consignan por video.
- Para numerales, las referencias escritas son palabras. WER y CER pueden superar el 100 % por texto añadido. El marcador cuenta el dígito y «uno» explícito, y excluye «un» y «una» por su ambigüedad como determinantes. El contador de material léxico añadido es superficial y la correferencia carece de anotación. BERTScore usa mBERT multilingüe, capa 9, sin IDF ni reescalado. Su promedio se informa junto a la conservación literal del valor.

## Reproducción local

Usar las rutas privadas de una copia autorizada de los cuatro ZIP que identifica SHA256SUMS.json. Para los comandos Bash, empezar dentro de este directorio y ajustar PRIVATE_DIR. Las poses y frases intermedias se escriben en ese directorio privado.

~~~bash
BASE_DIR="$(pwd)"
PRIVATE_DIR="/ruta/privada/de/trabajo"
SPLIT="$BASE_DIR/../lex_split.json"
VIDEOS="$PRIVATE_DIR/lex_files/development"
T52="$PRIVATE_DIR/t52"
T102="$PRIVATE_DIR/t102/forced_facts"
V62="$PRIVATE_DIR/v62"
mkdir -p "$PRIVATE_DIR/work/numbers" "$PRIVATE_DIR/work/lex" "$PRIVATE_DIR/results"
~~~

1. Descomprimir SLT_LSA_T52_CAL_pesos_evidencia_privada.zip en la carpeta T52. Debe contener frozen.json, text.model, 511203_ce_raw.safetensors y 511204_ce_raw.safetensors en su primer nivel. Descomprimir SLT_LSA_T102_evidencia.zip en la carpeta privada t102. Se usan sus módulos de forced_facts (visual, obra_pose, net_numpy, tokenizer y run). Descomprimir los dos archivos ZIP de V6.2 en V62, con sus subcarpetas LSA64_V6_2 y lsa_v63_study originales.
2. Obtener los videos A y B en las dos subcarpetas de VIDEOS por el procedimiento de ../lex_manifest.py con la opción --fetch development. Las rutas exactas se encuentran en ../lex_split.json. Los dos mosaicos identificados se excluyen de la comparación monovista. inputs/lex_dev_provenance.json permite verificar los hashes locales. Para numerales, fetch_numbers.py descarga exclusivamente las diez entradas Git del manifiesto y verifica OID y SHA-256.
3. Usar entornos independientes. Para T52 se usó Python 3.12, MediaPipe 0.10.21, OpenCV contrib 4.10.0.84, NumPy 1.26.4 y SciPy 1.17.1. Para métricas de superficie, SacreBLEU 2.5.1. Para BERTScore se usaron torch 2.5.1 (CPU), transformers 4.46.3 y bert-score 0.3.13. bert_T52.py verifica el SHA-256 del modelo en la carpeta mbert junto a su vocabulario y configuración. Para V6.2 y RGB se usaron MediaPipe 0.10.32, OpenCV contrib 4.13.0.92, NumPy 2.3.5, torch 2.10.0 (CPU), safetensors 0.7.0, SciPy y scikit-learn 1.8.0. Los dos modelos MediaPipe .task se encuentran dentro del ZIP estable. Esta réplica se ejecutó en Linux. La base Windows/Python 3.14 sigue correspondiendo al archivo confirmado por el usuario.

~~~bash
# Activar el entorno T52 y métricas
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$T102:$BASE_DIR/code"
python code/fetch_numbers.py inputs/handup_numerales.json "$PRIVATE_DIR/handup"
python code/baseline.py --data "$PRIVATE_DIR/handup" --weights "$T52" --out "$PRIVATE_DIR/work/numbers"
python code/aggregate.py "$PRIVATE_DIR/work/numbers/predictions.private.json" "$PRIVATE_DIR/results/numerales.json" "$PRIVATE_DIR/work/input_bert.private.json"
python code/closed_t52.py "$T52" "$PRIVATE_DIR/work/numbers" "$PRIVATE_DIR/results/forzado.json"
python code/lex_t52.py "$SPLIT" "$VIDEOS/B" "$T52" "$PRIVATE_DIR/work/lex"
# Activar el entorno de BERTScore
python code/bert_T52.py "$PRIVATE_DIR/mbert" "$PRIVATE_DIR/results/bert.json" "$PRIVATE_DIR/work/input_bert.private.json"
# Activar el entorno V6.2
unset PYTHONPATH
python code/v62_extract.py "$V62/LSA64_V6_2" "$SPLIT" "$VIDEOS/B" "$PRIVATE_DIR/work/v62B"
python code/v62_extract_ce.py "$V62/LSA64_V6_2" "$SPLIT" "$VIDEOS/A" "$PRIVATE_DIR/work/v62A" inputs/lex_dev_provenance.json
python code/v62_score.py "$V62" "$SPLIT" "$PRIVATE_DIR/work/v62B" "$PRIVATE_DIR/results/handup.json" "HandUp B"
python code/v62_score.py "$V62" "$SPLIT" "$PRIVATE_DIR/work/v62A" "$PRIVATE_DIR/results/suenaletras.json" "Sueñaletras A"
~~~

El tiempo, el consumo de memoria y los hashes de archivos que contengan tiempos pueden variar con el equipo. v62_score.py comprueba el ranking original de V6.2 contra AdaptedRecognizer.predict. El candidato usa la selección archivada con 25 % del score estable y el tratamiento de abstenciones del experimento.

Fuentes de los bancos. [Sueñaletras de CEDETi](https://www.cedeti.cl/recursos-gratuitos/tecnologias-inclusivas/suenaletras/) · [HandUp en el commit fijado](https://github.com/Avril2304/HandUp/tree/f6baaae16df94e8a58b0efeef378de09ac221ce3) · [Señario de la Confederación Argentina de Sordos](https://cas.org.ar/senario-de-terminos-y-expresiones-en-lengua-de-senas-argentina/) · [LSA64](https://facundoq.github.io/datasets/lsa64/)
