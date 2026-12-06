# Seis pronombres de LSA en los modelos congelados

Se evaluaron las seis entradas de HandUp de entradas.json. La categoría de tercera persona admite las dos formas españolas que figuran en la fuente, él/ella y ellos/ellas. Se mantuvieron las otras cuatro formas de la fuente: yo, nosotros, vos y ustedes. Las coordenadas H543 se obtuvieron del video por el procedimiento manuscrito en manos_fuente.py, incluidas las decisiones de recorte. Es un diagnóstico léxico con una sola toma por categoría y con distintas procedencias.

| Medición sobre seis tomas | T52 511203 | T52 511204 |
|---|---:|---:|
| Top-1/3/5 en elección entre seis alternativas | 1/3/5 | 1/3/5 |
| Macro-F1, elección cerrada | 0,0476 | 0,0476 |
| Top-1 de entrada vacía | 1/6 | 1/6 |
| Cobertura, generación libre | 6/6 | 6/6 |
| Generaciones con el pronombre explícito correcto | 0/6 | 0/6 |
| chrF++ / BLEU | 5,59 / 0 | 5,20 / 0 |
| WER / CER | 400 % / 448,15 % | 150 % / 211,11 % |
| BERTScore F1 | 0,6535 | 0,6825 |

Ante las seis entradas reales, 511203 eligió siempre *nosotros* y 511204 siempre la categoría *él/ella*. La elección usa la log-verosimilitud media por subtoken, incluido EOS, y la media en escala de probabilidad entre las variantes admitidas por categoría. En generación se registró la presencia de cada pronombre explícito y si toda la hipótesis coincide exactamente con alguna de sus formas. No se acreditan menciones implícitas o concordancia verbal como persona explícita. Las métricas de superficie y BERTScore usan la primera grafía editorial de cada categoría, una referencia idéntica para las dos redes. Se conservaron en privado las frases generadas.

El T116 congelado representa las seis categorías con seis vectores idénticos de ceros. Las comparaciones distinguibles fueron **0 de 15**. Se registró abstención en los seis empates, en cada condición. Si se rompieran al azar, los aciertos esperados en Top-1/3/5 serían 1/3/5 por azar. La evaluación no entrena ninguna cabeza nueva.

Se usaron 166 instantes con observación real. T52 requiere 48 pasos por ejemplo y se usó el índice más próximo sobre una rejilla linspace. Sus 288 posiciones contienen sólo 161 observaciones distintas, porque varios clips se grabaron a 6 Hz. T116 usó las 166 observaciones originales a la tasa observada para cada toma. En los controles originales de T52, blank borra coordenadas y máscara, zero conserva máscara y reloj, static repite la geometría media, shuffle permuta filas y reverse invierte la secuencia. wrong_source intercambia sólo las coordenadas, conservando el contexto de medida, según el código histórico. En T116 el donante se sustituye completo para conservar su tasa. El tiempo de la combinación encoding + elección cerrada + generación con coordenadas precalculadas tuvo medianas de 2,06 y 1,89 ms para 511203 y 511204 respectivamente. [Métricas por condición, denominadores y hashes](resultados.json) · [BERTScore con modelo, revisión y parámetros](bert.json)

## Reproducción

Partir de las poses de diccionario adquiridas por manos_fuente.py y del checkpoint T116 identificado en resultados.json. La entrega en research/fidelidad incluye el adaptador de T116 y el runtime recuperado de T52; los demás archivos de fuentes y pesos se describen en research/numerales/baselines/README.md y research/fidelidad/REPRODUCIR.md. En el ejemplo, T52_RUNTIME es la carpeta que contiene tokenizer.py, run.py, visual.py y net_numpy.py; T116_RESEARCH y T116_TOOLS son las carpetas de fuentes del proyecto T116 con el catálogo parametrizado; T116_ADAPTER es research/fidelidad/lectura que contiene external_scoring.py; METRICS es research/numerales/baselines/code. Las dependencias incluyen SciPy, NumPy, pose-format 0.10.0 y SacreBLEU 2.5.1. Ejecutar BERTScore con el entorno aislado y el modelo documentados en baselines/README.md. Los directorios se pasan por argumentos.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$T52_RUNTIME:$T116_ADAPTER:$T116_RESEARCH:$T116_TOOLS:$METRICS:$PYTHONPATH"
python pronombres.py ../entradas.json "$DICC_POSE" "$PESOS_T52" "$CHECKPOINT_T116" "$PRIV/resultados.json" "$PRIV/parejas_bert.json"
"$BERT_PYTHON" "$METRICS/bert_T52.py" "$BERT_WEIGHTS" "$PRIV/bert.json" "$PRIV/parejas_bert.json"
```
