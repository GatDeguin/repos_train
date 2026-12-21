# SLT‑LSA V10.1 · Asociación dentro de la emisión

Protocolo fijado antes de calcular las métricas. Ensayo exploratorio independiente de los modelos de V10. ¿Mejora la asociación léxica entre dos clips de una misma emisión si al ajustar se quitan las medias de cada emisión?

## Datos y partición

- Sólo las 6.744 poses TRAIN de las 50 emisiones del manifiesto V5. Comprobar `v8_data.jobs`, el cierre `through-6744.json` y cada archivo con `verified`. Sin video, audio, pesos previos, DEV ni TEST.
- Mantener el vocabulario V10 del TRAIN completo, `concepts.json` con SHA‑256 `73a0a9818ad41a731e7e8cf5baf6b0310291e06a35baf310bd1852255b330e35`. Son 361 términos y dos indicadores débiles de negación y pregunta de la referencia española. Sólo el inventario está fijado con los cinco pliegues, inclusive sus frecuencias mínimas de inclusión. No se estudia vocabulario nuevo ni se dispone de límites temporales de señas.
- Ordenar las emisiones por el SHA‑256 de su identificador y asignar cíclicamente a cinco pliegues. Cada clip se predice una vez, sólo con los otros cuatro pliegues de ajuste. Evaluar sobre pares de la misma emisión, disjuntos y elegidos antes de crear las etiquetas. Ordenar por segundos y clave. Juntar vecinos si el más largo dura como máximo 1,10 veces lo que dura el corto. Si se excede el límite, descartar el corto y avanzar uno. Se conservan todos los clips para ajuste y predicción, incluso los que queden sin par.

## Cuatro ajustes fijos

Para los 84 puntos de manos y cara usar las medias y desvíos temporales de cada coordenada válida y la media de la magnitud absoluta de sus incrementos en pasos válidos. Devolver cero si faltan observaciones. Regresión ridge multisalida con penalización igual a 0,1 veces el número de clips de ajuste. Dividir cada columna de X por su desvío poblacional global de ajuste con piso 0,0001. No reescalar Y. Sin búsqueda de hiperparámetros.

1. **base** usa X e Y centradas por la media global de ajuste.
2. **within** resta a X e Y la media de su emisión de ajuste.
3. **shuffle** repite within tras permutar conjuntamente las filas de Y dentro de cada emisión de ajuste, sin alterar las referencias de evaluación. Generador NumPy PCG64 con semilla 10100 más el índice de pliegue de 0 a 4.
4. **availability** repite within sustituyendo X por logaritmo natural de la duración y fracción de cuadros disponibles de cada uno de los 101 puntos.

Al predecir un clip individual usar únicamente el centro global y las escalas del conjunto de ajuste, y sumar la media global de Y de ajuste. Nunca centrar por la emisión retenida. Las salidas son puntajes sin calibrar.

## Lectura predefinida

La medida principal es `v10_specific.specific` sobre los pares reunidos de los cinco pliegues, con tolerancia ±0,00001 y medio crédito para empates. Se compara el cambio de puntaje de términos exclusivos de un lado contra el de términos exclusivos del otro. Se promedia primero por par elegible y luego sobre pares. Informar también la versión exacta, por emisión, sin la mayor fuente y por pliegue. Para cada indicador, ordenar por su puntaje los pares de etiquetas discordantes con idéntica tolerancia. Considerar insuficiente una cobertura menor que 20 pares o cinco emisiones.

Informar la diferencia de within frente a cada alternativa con percentiles 2,5 y 97,5 de 5.000 remuestreos emparejados de emisiones elegibles con reemplazo y ponderación por pares, PCG64 con semilla 10101. Describir una mejora consistente sólo si las tres cotas inferiores léxicas son positivas y within supera a base en al menos cuatro pliegues. Estos intervalos son descriptivos, con predicciones fijas y entrenamientos solapados. Un solo barajado sirve de control negativo. Una asociación favorable no demuestra que el modelo entienda el significado ni traduzca LSA continua.

## Reproducción

Desde el directorio de datos con `slt/tools` en PYTHONPATH y las dependencias del proyecto instaladas, ejecutar con un hilo.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest slt_lsa.test_v10_within
python -B -m slt_lsa.v10_within annotations.csv v8/prior/units5/training.json pose10 r10/concepts.json within10
```

El directorio de salida guarda el protocolo antes del ajuste, cinco archivos NPZ de predicciones con claves anónimas y pares locales de cada pliegue y `summary.json`. No se incluye texto de las referencias.
