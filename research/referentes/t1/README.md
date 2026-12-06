# T1 recuperado y comparado en tres fuentes argentinas

Se recuperaron el codificador temporal T1, el evaluador de sus 256 videos históricos y las variantes T2, T3 y T1 con recuperación corporal. Se restauraron los seis ZIP originales y se verificaron sus SHA-256 antes de cargar los pesos. Se ejecutaron los módulos originales de las ramas y su lógica de combinación. Se seleccionaron las entradas únicamente por su inclusión previa en desarrollo, la disponibilidad de una sola vista y su etiqueta de referencia. Sin reentrenamiento ni ajuste de umbrales.

Al recontar los rankings archivados para los 256 videos RGB históricos, T1 acertó 236, el candidato RGB previo 216 y la estable V6.2 206. Los tres emitieron en 243 videos. T1 tuvo 242 aciertos Top-3 y 243 Top-5. El panel incluyó 64 clases con dos repeticiones de los señantes 009 y 010. Estas son cifras reconstruidas de las predicciones originales; la ejecución actual aplicó los seis modelos a las tres fuentes siguientes. [Verificación y hashes](procedencia.json) · [Ejecución histórica de extracción](https://github.com/GatDeguin/repos_train/actions/runs/46870076893)

| Clasificador | HandUp, Top-1/3/5 sobre 10 | Sueñaletras, Top-1/3/5 sobre 10 | UNCuyo, emisiones para «dos horas» y «tres horas» |
|---|---:|---:|---:|
| V6.2 | 7 / 8 / 8 | 1 / 1 / 1 | 0/2 |
| RGB anterior | 7 / 8 / 9 | 1 / 3 / 4 | 0/2 |
| T1 | **9 / 9 / 9** | **2 / 3 / 4** | 0/2 |
| T2 | 8 / 9 / 9 | 1 / 3 / 4 | 0/2 |
| T3 | 8 / 9 / 9 | 1 / 2 / 3 | 0/2 |
| T1 con recuperación corporal | 9 / 9 / 9 | 2 / 3 / 4 | 0/2 |

**Las diez tomas de HandUp son copias de LSA64, todas del señante 001, repetición 001.** Se verificó SHA-256 por toma contra los diez originales históricos recortados. El señante pertenece al grupo de entrenamiento de T1. En esta fuente, T1 ubicó «moneda» y «perfume» primero, con nueve aciertos en nueve emisiones y macro-F1 de 0,90. «Hombre» tenía menos de doce cuadros admitidos por la interfaz, que bloqueó la inferencia en todos los modelos.

En las diez tomas de Sueñaletras, todos los modelos emitieron diez veces. T1 recuperó «aparecer» y «moneda», con 20 % de precisión y macro-F1 de 0,167. El RGB previo acertó «moneda», con 10 % de precisión y macro-F1 de 0,067. Hubo una corrección y cero pérdidas Top-1 frente al RGB previo; en Top-5 T1 perdió «amargo» y añadió «lejos». Para T1 la toma original dio 2/10, el cuadro central repetido 3/10, el orden inverso 3/10 y el barajado 1/10. En HandUp esos controles dieron 9/10, 4/10, 2/10 y 4/10. Vacío y máscara/duración sin coordenadas dieron abstención completa en cada fuente y modelo. El resultado de Sueñaletras no sustenta una ventaja temporal robusta y se desconoce la independencia de sus señantes. [Resultados por clase, fuente y control](resultado.json)

Ninguna de las 64 etiquetas del reconocedor corresponde a «dos horas» o «tres horas». Para estas tomas tiene sentido medir emisiones incorrectas o abstenciones. Los seis modelos se abstuvieron en ambas entradas de UNCuyo y en todos sus controles. Los 88 y 64 instantes proceden del extractor real V6.2 usando los tiempos de presentación originales. La rama corporal congelada sólo puede intervenir si T1 se abstiene y se satisfacen los criterios históricos de acuerdo, autenticidad, confianza y margen. En estos 22 casos no añadió ninguna emisión correcta. Las comparaciones de traducción continua requieren otra salida y otros referentes. [Recepción de las tomas de UNCuyo](../composicion/v62_horas_tiempos.json)

El máximo del proceso fue de 483.596 KiB en Linux CPU. La puntuación en lote de las seis variantes, compartiendo cálculos, empleó 0,435 s para HandUp, 0,056 s para Sueñaletras y 0,015 s para las horas. Esos tiempos excluyen la extracción audiovisual y corresponden al primer proceso ejecutado, con HandUp al inicio. En un segundo proceso se restauraron otra vez los seis ZIP y se reprodujeron todas las métricas, controles, decisiones por clase y hashes de entradas.

## Reproducción

El directorio de base BASE contiene los dos ZIP de V6.2 y del RGB previo; los otros cuatro ZIP recuperados se colocan en INVESTIGACION. Sus nombres y hashes exactos están en evaluar.py y resultado.json. NUM identifica research/numerales del commit 2bc657cb68257e1bbffeaa232c9e02c3cbf2d968. Las tres carpetas de coordenadas privadas se regeneran con baselines/code/v62_extract.py y v62_extract_ce.py del estudio numérico y con ../composicion/estable_horas.py usando --tiempos-gif. Las referencias RGB se leen para comprobar el Top-5 íntegro de las dos versiones anteriores, en las tres fuentes y los seis controles. Los NPZ, videos y pesos se conservan fuera de esta entrega. Se necesita el mismo entorno CPU de NumPy, PyTorch y safetensors de la extracción V6.2, con las dependencias originales de los paquetes de investigación. [Estudio numérico](https://github.com/GatDeguin/repos_train/tree/2bc657cb68257e1bbffeaa232c9e02c3cbf2d968/research/numerales)

```bash
python evaluar.py "$BASE" "$INVESTIGACION" "$NUM/procedencia/abiertos.json" "$NUM/baselines/results" "$POSE_HANDUP" "$POSE_SUENALETRAS" "$POSE_HORAS_PTS" ../composicion/v62_horas_tiempos.json "$PRIVADO/resultado.json"
python verificar_historia.py "$INVESTIGACION" "$BASE" "$NUM/procedencia/sha256_cut_matches.json" "$PRIVADO/resultado.json" "$PRIVADO/procedencia.json"
```
