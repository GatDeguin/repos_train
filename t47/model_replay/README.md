# T47 — Comparación congelada sobre CAL RGB de 128 clips

## Resultado

Se recuperaron los archivos exactos de V6.2 y del mejor candidato RGB, y se ejecutó inferencia local real de sus dos componentes SVM y de dos modelos T45 congelados. La comparación usa **exclusivamente 128 clips de los señantes históricos 7–8, repetición 2**. Son datos DEV/CAL ya usados por el proyecto; no constituyen un banco nuevo ni señantes desconocidos.

**No aparece una mejora del mejor resultado RGB completo:** T45 prefijos obtiene 109/128 frente a 111/128 del resultado histórico del candidato fusionado sobre exactamente los mismos bytes. V6.2 completo y la fusión RGB no se reinfirieron aquí: requieren Torch, ausente del entorno local. No se reemplazó silenciosamente ninguna rama.

La política de integridad geométrica ya congelada en T46 sí fue reaplicada: elimina las 121 emisiones de cada T45 ante geometría nula, manteniendo intactas todas las decisiones de los 128 clips originales y de los otros controles. Esto confirma esa protección de entrada en otro panel histórico; no demuestra mejora semántica.

## Cohorte y trazabilidad

- Respaldo privado T44: SHA-256 `5fb836cade95a7e4b1f7b33e7987ec5dd51c686774458dc49b164b368c90e544`.
- Único ZIP interno abierto: `github-actions-artifact-15565257420.zip`.
- SHA-256 del ZIP interno: `eae839931cd720b9559949a2531b35dda30e6e91e65fd877a7b30440df9e2501`; coincide exactamente con `camera-v62-dev.zip` del experimento recuperado.
- 64 clases × 2 señantes × 1 repetición = **128 muestras**. Cada clase permanece en el denominador, incluyendo abstenciones.
- Se verificaron todos los hashes de las 128 poses antes de inferir. No se abrieron arrays de los señantes 9–10. No hubo ajuste, entrenamiento, búsqueda de umbrales ni selección.
- T45 entrenó con señantes 1–4 y seleccionó usando 5; V6.2/candidato RGB usaron 1–6. Son modelos congelados con distinta historia de entrenamiento, no una comparación controlada de arquitecturas.
- El origen de los pesos DPC de terceros no permite afirmar independencia absoluta del proyecto.

## Inferencia efectivamente realizada

Todos los conteos Top-k usan denominador 128. F1 incluye abstenciones como errores.

| Modelo ejecutado | Top-1 | Top-3 | Top-5 | Emitidos | Abstenciones | Precisión al emitir | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Componente SVM adaptado de V6.2 | 95 | 113 | 114 | 119 | 9 | 79,83% | 73,75% |
| Componente SVM del candidato RGB | 104 | 113 | 114 | 119 | 9 | 87,39% | 82,66% |
| T45 relaciones, entrenamiento completo | 109 | 114 | 117 | 121 | 7 | 90,08% | 85,36% |
| T45 relaciones, entrenamiento con prefijos | 109 | 115 | 117 | 121 | 7 | 90,08% | 85,73% |

Los componentes SVM **no son V6.2 completo ni el mejor candidato RGB fusionado**. V6.2 combina DPC y SVM; el candidato seleccionado añade otra fusión con V6.2.

Por señante, sobre 64 clips cada uno:

| Modelo ejecutado | Señante 7 | Señante 8 |
|---|---:|---:|
| SVM V6.2 | 51 | 44 |
| SVM RGB | 56 | 48 |
| T45 completo | 56 | 53 |
| T45 prefijos | 55 | 54 |

T45 prefijos y completo coinciden en 106 aciertos, cambian tres aciertos en cada dirección y fallan ambos en 16. No hay ganancia Top-1 entre esos dos modelos en este panel.

## Referencias históricas recuperadas, sin reinferencia actual

Estas cifras se leyeron de `selection.json`, sección `new_dev`, del ZIP original recuperado. Los hashes de los datos coinciden con los de la ejecución nueva.

| Referencia completa | Top-1 | Top-3 | Top-5 | Emitidos | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| V6.2 | 107/128 | 116/128 | 117/128 | 119/128 | 83,29% |
| Mejor candidato RGB fusionado | 111/128 | 113/128 | 116/128 | 119/128 | 88,18% |

Por tanto, T45 prefijos tiene +2 aciertos frente a la referencia V6.2 y −2 frente al mejor candidato; Top-3 es −1 y +2, respectivamente. Es una comparación agregada contra evidencia archivada exacta, no una nueva reproducción de las dos fusiones. Faltan sus predicciones por clip para calcular cambios pareados.

## Controles negativos

Aciertos Top-1 emitidos, siempre sobre 128. Los conteos estático/desordenado/invertido miden retención de la etiqueta original; esas perturbaciones no garantizan que toda seña cambie de significado.

| Control | SVM V6.2 | SVM RGB | T45 completo | T45 prefijos |
|---|---:|---:|---:|---:|
| Original | 95 | 104 | 109 | 109 |
| Estático | 20 | 32 | 36 | 46 |
| Invertido | 40 | 48 | 41 | 42 |
| Desordenado | 55 | 83 | 63 | 77 |
| Desordenado conservando máscaras | 78 | 97 | 86 | 94 |
| Geometría cero, máscara y duración conservadas; política original | 0 | 0 | 1 | 1 |
| Vacío | 0 | 0 | 0 | 0 |

Los T45 originales emiten 121 respuestas ante geometría cero, de las cuales 120 son incorrectas. Los SVM rechazan las 128 entradas degeneradas mediante su contrato previo.

Se reaplicó la función exacta `usable_hand_frames` de T46: al menos dos puntos finitos, visibles y distintos dentro de una mano en algún frame. Su SHA-256 es `eb40435ea9333a3ee4c3acab16e63ebf3aca86eb738bf67ccd1f634f44170a62`, recuperada del ZIP T46 verificado.

| Política ya existente | T45 completo | T45 prefijos |
|---|---:|---:|
| Emisiones ante geometría cero, antes | 121/128 | 121/128 |
| Emisiones ante geometría cero, con integridad T46 | 0/128 | 0/128 |
| Decisiones originales modificadas | 0/128 | 0/128 |
| Decisiones modificadas en otros controles | 0 | 0 |

Se reutilizaron las puntuaciones congeladas y se recalculó la admisión con las poses originales. No se entrenó ni recalibró. **Es una prueba de admisión de clips completos**, no una reproducción de la puerta de emisión de T46 a intervalos fijos.

## Recursos y tiempos medidos

Entorno: Linux, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, variables de hilos fijadas en 2. No representa el equipo Windows/Python 3.14 del usuario.

Una pasada de cronometraje por los 128 clips, incluyendo cálculo de características y puntuación, produce:

| Modelo | Mediana por clip | P95 |
|---|---:|---:|
| SVM V6.2 | 17,959 ms | 18,903 ms |
| SVM RGB | 18,512 ms | 19,373 ms |
| T45 completo | 0,446 ms | 0,543 ms |
| T45 prefijos | 0,430 ms | 0,528 ms |

La integridad geométrica sola mide 0,110 ms de mediana y 0,152 ms P95. No sumar percentiles marginales para inventar un tiempo total. Pico RSS del proceso principal: **215.520 KiB**, incluyendo carga de datos, pesos y evaluación.

Estos tiempos excluyen decodificación RGB, MediaPipe, cámara, transmisión, generación de texto e interfaz. No equivalen a latencia extremo a extremo.

## Verificación y reproducción

`audit_replay.py` realizó **2.077 comprobaciones** sobre rankings, Top-1/3/5, denominadores, macro-F1, clases, señantes, hashes, inmutabilidad del script y efectos de la política de integridad. Es una auditoría aritmética independiente de las predicciones exportadas, no una segunda extracción ni segunda inferencia de características.

Comandos desde esta carpeta, conservando la estructura de archivos recuperados:

```bash
python replay_cal128.py
python replay_cal128.py --execute --profile numeric_components
python replay_integrity.py
python audit_replay.py
```

El primer comando solo verifica archivos y manifiesto; no lee arrays de poses. El modo `complete` tiene una guarda y aborta si faltan Torch/safetensors. Está preparado para usar el código original de ambas fusiones, pero no fue ejecutado en este entorno.

Archivos:

- `output/replay.json`: métricas, rankings por ID, métricas por clase/señante, controles, tiempos y recibos de las 128 poses.
- `output/integrity_replay.json`: antes/después de la política T46, rankings y decisiones cambiadas.
- `output/arithmetic_audit.json`: comprobaciones independientes y comparaciones pareadas.
- `output/preflight.json`: hashes de todos los modelos, código y archivo de datos.
- `output/runtime.json`: versiones reales del entorno.
- `output/run.log`: salida de la ejecución local.

No se modificaron V6.2, los pesos del candidato, modelos T45, producción ni `main`. No se publicaron poses, videos ni pesos en este trabajo. **No promover**: falta mejora sobre el mejor candidato, sensibilidad temporal sigue siendo insuficiente y no existe aquí evaluación de traducción continua.

