# Transferencia de un reconocedor saudí a tomas argentinas

Se recuperó de Digital Fingers Team el Conformer SLI Sentences Phone v1 (4,5 millones de parámetros según sus autores). El modelo fue preentrenado con KArSL y ajustado con Isharah. Se usó su última representación visual antes de la cabeza para glosas saudíes, en CPU, sin modificar los pesos. La salida de glosas del ONNX ampliado es idéntica a la del ONNX oficial en la comprobación con una toma de ajuste. Los pesos están bajo CC BY-NC-SA 4.0. [Ficha del modelo](https://huggingface.co/DF-Team/sli-sentences/tree/d4dab591cc04b109ca91e8cf23a451477fdce903) · [Revisión y hashes](model.json)

La tarea de elección consiste en recuperar la etiqueta de la demostración de Sueñaletras más parecida al clip de HandUp. Las 16 parejas de ajuste sirvieron para seleccionar entre el encoder congelado y la fusión con distancias entre dedos, hombros, caderas, rasgos faciales y manos. Validación cruzada en ajuste seleccionó el encoder puro con 8/16 aciertos. El diagnóstico de desarrollo usa 14 conceptos distintos ya abiertos por experimentos históricos. Los datos contienen una plantilla por concepto. No se certificó independencia entre personas. [Diseño fijado antes de puntuar](protocol.md)

| Sobre 14 consultas | Top-1 | Top-3 | Top-5 | Macro-F1 |
|---|---:|---:|---:|---:|
| Conformer con la secuencia original | 10 | 10 | 11 | 0,631 |
| Sólo postura del cuadro central | 7 | 8 | 8 | 0,457 |
| Cuadros barajados | 9 | 10 | 11 | 0,571 |
| Orden inverso | 7 | 10 | 11 | 0,429 |
| Sin rasgos de cara | 9 | 10 | 11 | 0,571 |
| Sin rasgos de torso y brazos | 8 | 9 | 11 | 0,464 |
| Distancias de contacto solas, secuencia original | 2 | 4 | 5 | 0,056 |
| DTW histórico en las mismas alternativas | 4 | 8 | 8 | 0,179 |

Catorce de catorce consultas con geometría original recibieron respuesta. Vacío y máscara sin geometría se abstuvieron en 14/14 por condición. Duración con visibilidad sola y donante de otro concepto acertaron 0/14. El beneficio pareado respecto de DTW fue de siete correcciones y una regresión. Diez consultas eran copias históricas de LSA64 y contribuyeron con ocho aciertos del encoder frente a tres de DTW. En las cuatro restantes, el encoder acertó jueves y tomate; DTW acertó manzana; ambos fallaron pan. El barajado perdió sólo hombre. Como la ventaja sobre barajado fue de un acierto y la condición fijada era dos, quedaron cerradas las 12 nuevas parejas elegidas por metadatos, además de las reservas previas. [Medición por clase y por estrato](lexico.json) · [Manifiesto de la nueva reserva](new_holdout.json)

Con la configuración ya elegida, el banco histórico de diez numerales, con el plano frontal de HandUp y las tomas Sueñaletras, alcanzó 2/10 Top-1, 6/10 Top-3 y 8/10 Top-5. Estático alcanzó 4/10. El prototipo DTW anterior en el plano frontal había alcanzado 3/10 y el clasificador especialista SIGNALIS 6/10 en el cuadro completo. Esto limita cualquier afirmación de generalización del resultado léxico. [Resultados numéricos](numerales.json)

En los cuatro pasajes de CN Sordos ya localizados mediante imágenes del artículo lingüístico, el ejemplo 4 tomó como vecino más cercano al 5 (ambos expresan personas sordas). En sentido inverso, el ejemplo 5 prefirió el 16 (empresas) y puso el 4 segundo. Hubo dos consultas, cada una frente a tres alternativas, en un mismo programa. Estático, barajado e inverso acertaron 0/2. Se usaron ventanas de 39 cuadros centradas en el fotograma verificado y el mismo tamaño relativo de recorte alrededor de la persona que señaba. Esto comprueba sólo una recuperación de referente en una dirección. Los cuatro ejemplos contienen plural; el diagnóstico no puede medir discriminación singular/plural. [Mediciones en los pasajes anotados](context_result.json)

En la reproducción por prefijos cada 250 ms, se calcularon 130 actualizaciones sobre las 14 consultas léxicas. La mitad de las actualizaciones tardó hasta 4,62 ms y el percentil 95 fue 5,89 ms, sobre coordenadas ya extraídas. Diez de catorce clips mostraron alguna etiqueta equivocada antes de su última actualización. La mediana retrospectiva de estabilización fue 0,87 s entre los diez aciertos finales. El primer estado codificado cambió al añadir cuadros en 115/115 comparaciones (distancia coseno superior a 0,0001). El encoder es bidireccional y el replay recalcula el prefijo completo. Los clips carecen de anotaciones de inicio/final de la unidad y esa mediana no mide detección de límites ni tiempo de respuesta de una cámara física. La extracción de las 14 consultas procesó 475 cuadros en una suma de 13,24 s por archivo, incluida la inicialización del extractor y con dos procesos. El scoring de las 14 consultas originales tomó 65 ms en la ejecución informada. Pico del proceso de evaluación 152.592 KiB. [Replay](prefix_result.json)

## Reproducción

Usar un entorno Python 3.12 con numpy 1.26.4, mediapipe 0.10.21, opencv-contrib-python 4.10.0.84, onnxruntime 1.23.2 y onnx 1.20.0. Los derivados de video para los diagnósticos adicionales se generaron con FFmpeg 7.1.5. Mantener los insumos y las poses en un directorio privado. Asignar NUM al directorio research/numerales del commit 2bc657cb68257e1bbffeaa232c9e02c3cbf2d968, WORK a una carpeta de trabajo local y CN a los cuatro videos ya adquiridos por el procedimiento de plural/rgb_access.py de ese commit. Ejecutar desde esta carpeta.

```bash
sha256sum -c frozen.sha256
python acquire.py "$WORK/model"
export PYTHONPATH="$WORK/model:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$NUM/referencias_numericas/adquirir.py" "$WORK/source" --lex
python extract.py "$NUM/procedencia/abiertos.json" "$WORK/source/lex" "$WORK/features" --workers 2
python evaluate.py "$WORK/model/sli-sentences-phone-v1.onnx" "$NUM/procedencia/abiertos.json" "$WORK/features" "$WORK/dev.json"
python summarize.py "$WORK/dev.json" "$NUM/procedencia/abiertos.json" "$NUM/lex_dev.json" "$WORK/lexico.json"
python prefix.py "$WORK/model/sli-sentences-phone-v1.onnx" "$WORK/features" "$WORK/prefijos.json"
python histories.py "$WORK/source/fit" "$WORK/source/val" "$CN" "$NUM/plural/anchors.json" "$WORK/extra"
python extract.py "$WORK/extra/numerales.json" "$WORK/extra" "$WORK/features" --workers 2
python -c 'import json,sys; from pathlib import Path; a,b,c=map(Path,sys.argv[1:]);c.write_text(json.dumps(json.loads(a.read_text())+json.loads(b.read_text())))' "$NUM/procedencia/abiertos.json" "$WORK/extra/numerales.json" "$WORK/combinado.json"
python evaluate.py "$WORK/model/sli-sentences-phone-v1.onnx" "$WORK/combinado.json" "$WORK/features" "$WORK/numeros.json" --split numerales
python context_probe.py extract "$WORK/extra" "$WORK/context" "$WORK/model/sli-sentences-phone-v1.onnx" "$WORK/contexto.json"
python context_probe.py score "$WORK/extra" "$WORK/context" "$WORK/model/sli-sentences-phone-v1.onnx" "$WORK/contexto.json"
```

Los identificadores del conjunto separado pueden regenerarse con bank.py usando el ZIP argentino, el catálogo y árbol fijados de HandUp, y NUM/lex_split.json. bank.py sólo lee metadatos, incluso para las doce nuevas parejas. La variación de tiempos y RSS entre equipos no afecta la puntuación.
