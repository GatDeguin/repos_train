# ¿Cuándo conviene que el buscador se abstenga?

En desarrollo, el umbral del encoder SLI redujo las respuestas incorrectas cuando faltaba la plantilla de 14/14 a 3/14. También descartó siete de las diez señas que el buscador recuperaba correctamente. La precisión entre respuestas emitidas pasó de 10/14 (71,4 %) a 3/4 (75,0 %). Para esos 3/4, el intervalo descriptivo de Wilson al 95 % es 30–95 %. La evidencia disponible no justifica activar este umbral en la aplicación.

| 14 consultas de desarrollo | Aciertos con plantilla | Emisiones con plantilla | Precisión si emite | Falsas aceptaciones sin plantilla | Aciertos en los dos escenarios |
|---|---:|---:|---:|---:|---:|
| SLI siempre emite si hay geometría | 10/14 | 14/14 | 10/14 | 14/14 | 10/28 |
| SLI con umbral | 3/14 | 4/14 | 3/4 | 3/14 | 14/28 |
| DTW siempre emite si hay geometría | 4/14 | 14/14 | 4/14 | 14/14 | 4/28 |
| DTW con umbral | 0/14 | 0/14 | Sin emisiones | 0/14 | 14/28 |
| Abstenerse siempre | 0/14 | 0/14 | Sin emisiones | 0/14 | 14/28 |

El evaluador utilizó primero sólo las 16 consultas de alineación. Cada consulta generó dos decisiones, con la plantilla correcta disponible y después de retirarla. La confianza es la diferencia relativa entre las distancias a los dos primeros vecinos. El protocolo fijó cómo elegir los umbrales antes de calcularlos. El ajuste los fijó en 0,263413 para SLI y 0,454672 para DTW. En alineación, SLI emitió correctamente una vez y rechazó las 16 consultas sin plantilla, mientras que DTW se abstuvo en ambos escenarios de las 16 consultas. El umbral y las huellas del protocolo, modelo, manifiesto y programa quedaron guardados antes de iniciar la evaluación de desarrollo en otro proceso. Las galerías completas tenían 16 plantillas de alineación y 14 de desarrollo, con conceptos disjuntos. [Protocolo](protocolo.md) · [Umbrales fijados](umbrales.json) · [Alineación](alineacion.json)

El SLI calibrado acertó «jueves», «copiar» y «perfume» y falló al emitir para «pan». Al retirar el referente, las falsas aceptaciones se dieron para «tomate», «pan» y «lejos». En las cuatro consultas sin guantes hubo dos emisiones con una correcta y dos falsas aceptaciones en la galería incompleta. En las diez copias históricas de LSA64 hubo dos emisiones correctas y una falsa aceptación. No hay identidades verificadas para calcular métricas por señante. Top-1/3/5 sobre todas las consultas con el umbral dio 3/3/3 y el macro-F1 fue 0,214. Sin el umbral, los valores fueron 10/10/11 y 0,631. En el recuento conjunto por consulta, seis mejoraron, dos empeoraron y seis quedaron igual. La prueba exacta bilateral de signos para las ocho que cambiaron da p = 0,289. Las dos versiones de una consulta comparten el mismo video y no representan 28 observaciones independientes. [Mediciones y desgloses por concepto](desarrollo.json)

| Control SLI con umbral | Emisiones con plantilla | Aciertos con plantilla | Falsas aceptaciones sin plantilla |
|---|---:|---:|---:|
| Secuencia original | 4/14 | 3/14 | 3/14 |
| Cuadro central repetido | 3/14 | 1/14 | 3/14 |
| Cuadros barajados | 4/14 | 3/14 | 2/14 |
| Orden inverso | 5/14 | 4/14 | 3/14 |
| Vacío | 0/14 | 0/14 | 0/14 |
| Máscara y duración sin geometría | 0/14 | 0/14 | 0/14 |

La cifra conjunta supone cantidades iguales de consultas conocidas y consultas sin plantilla. Bajo ese supuesto, abstenerse siempre empata al SLI calibrado. Como análisis descriptivo, si la fracción de consultas efectivamente presentes fuera p y se conservaran estas tasas, SLI con umbral ganaría a ambas políticas constantes («siempre emitir» y «siempre abstenerse») sólo para 0,50 < p < 11/18 ≈ 0,61. Ese cálculo deriva de los recuentos de esta muestra y no estima la frecuencia de señas desconocidas de una cámara.

La latencia mediana en CPU para SLI original fue 5,15 ms y el percentil 95, 6,99 ms, por consulta contra la galería completa a partir de coordenadas ya extraídas. Para DTW fueron 1,81 ms y 2,23 ms. El máximo del proceso de evaluación completo fue 146.096 KiB. La retirada de plantillas simula vocabulario ausente a partir de clips de diccionarios y de las mismas consultas evaluadas anteriormente. No mide cortes deficientes, lengua continua espontánea ni falsos disparos por hora. La siguiente medición útil requiere consultas reales ajenas a la galería desde el diseño, incluyendo transiciones, y un mínimo de cobertura definido por el uso previsto.

## Reproducir

Preparar en privado el modelo y las coordenadas con el procedimiento de [extracción del encoder](../encoder/README.md) y el [repositorio de la referencia DTW](https://github.com/GatDeguin/repos_train/blob/2bc657cb68257e1bbffeaa232c9e02c3cbf2d968/research/numerales/REPRODUCIR.md). NUM identifica el directorio research/numerales de ese commit. Las rutas SLI_POSE y DTW_POSE contienen alignment/A, alignment/B, development/A y development/B. PESOS identifica el ONNX oficial. RESULTADOS es un directorio de salida nuevo; el programa evita sobrescribir un umbral previo durante el ajuste. Desde esta carpeta, ejecutar los dos pasos en orden.

```bash
export PYTHONPATH="$(cd ../encoder && pwd):$NUM"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$RESULTADOS"
python calibrar.py ajustar "$NUM/procedencia/abiertos.json" "$PESOS" "$SLI_POSE" "$DTW_POSE" "$RESULTADOS/umbrales.json" "$RESULTADOS/alineacion.json"
python calibrar.py evaluar "$NUM/procedencia/abiertos.json" "$PESOS" "$SLI_POSE" "$DTW_POSE" "$RESULTADOS/umbrales.json" "$RESULTADOS/desarrollo.json"
```

En una segunda ejecución desde el ajuste, la constancia de umbrales fue idéntica byte por byte y todos los recuentos y métricas por clase y control coincidieron. Tiempo y memoria se registran por ejecución.
