# El tramado de dos GIF de duración

Se evaluó una sola receta exploratoria después de observar el tramado de los GIF de desarrollo. El protocolo se fijó antes de medir esta variante. Cada pasada utilizó los mismos cuadros, un rastreador Holistic nuevo por clip y los mismos parámetros. El tratamiento aplicó mediana 3×3 al RGB de tamaño original y luego Lanczos a ancho 480. El comparador recibió el RGB original. Los dos artefactos de la fuente quedaron identificados por SHA-256 y las cuatro secuencias de coordenadas se identifican por separado. El archivo cobertura.json contiene los tiempos y las formas exactas. La igualdad de los tiempos de muestra se comprobó mediante digest.

| Medida | Nativo | Mediana y Lanczos |
|---|---:|---:|
| Cuadros con mano, «dos horas» | 0/59 | 1/59 |
| Cuadros con mano, «tres horas» | 9/43 | 2/43 |
| Cuadros con ambas manos, entre los dos GIF | 3/102 | 0/102 |
| Extracción de ambos GIF, con inicialización | 1,82 s | 2,64 s |
| Aciertos binarios sobre los dos GIF | 0/2 | 1/2 |
| Abstenciones binarias | 1/2 | 0/2 |
| Macro-F1 binaria | 0 | 0,333 |
| Precisión condicional binaria | 0/1 | 1/2 |
| Aciertos Top-1, Top-3 y Top-5 entre diez cardinales | 0/2 cada uno | 0/2 cada uno |

La pasada filtrada produjo «dos» en ambas consultas. El resultado binario de 1/2 se repitió con inversión, barajado, donante contrario y el clasificador de duración y máscara. Estático, vacío y coordenadas anuladas produjeron dos abstenciones en el lector geométrico. El DTW congelado acertó 0/2 en la decisión binaria con ambas extracciones. Los rangos por consulta y por condición se conservan íntegros en los dos JSON. El filtro redujo el número total de cuadros con manos, elevó el costo de extracción y dejó sin distinguir los dos valores. Continúa cerrada la reserva.

Para repetir, usar el intérprete VISION con Mediapipe Holistic 0.10.21, OpenCV y Pillow. El intérprete para puntuar requiere scipy, numpy y el módulo score de la ejecución numérica. La ruta MEDIA debe contener únicamente los dos GIF de desarrollo conocidos o sus copias verificables. A y B deben ser los bancos de diez entradas de Sueñaletras y HandUp; en HandUp se usó la vista frontal congelada. El script verifica el digest ade025bad91d0c3d8166c60d66dcee0acd0b280e2eaf0513e0e0b702e02dfecf de las plantillas antes de puntuar.

```sh
export OPENBLAS_NUM_THREADS=1
"$VISION" extraer_tramado.py "$MEDIA" "$TRABAJO" cobertura.json
PYTHONPATH="$RUTA_SCORE" python puntuar.py "$A" "$B" "$TRABAJO" "$SALIDA"
```
