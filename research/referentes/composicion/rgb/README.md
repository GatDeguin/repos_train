# Transferencia del número con RGB local alrededor de la muñeca

DINOv2-small obtuvo 3/20 en la recuperación de diez numerales aislados al dejar fuera por turno cada colección. Borrar el centro del parche conservó 3/20 y trasladarlo un ancho horizontalmente aumentó los aciertos a 6/20. Ningún acierto pleno del parche original coincidió con los seis de la región desplazada. Con esta muestra, el sistema no demostró que la forma de la mano explique sus aciertos. Cada clase aporta una toma por colección. La identidad de las personas entre colecciones no fue verificada. [Protocolo](protocolo.md) · [Resultados por toma, clase, fuente y condición](resultados.json)

| Entrenamiento → consulta | Top-1 | Top-3 | Top-5 | Macro-F1 | Cobertura |
|---|---:|---:|---:|---:|---:|
| Sueñaletras → HandUp frontal | 2/10 | 5/10 | 7/10 | 0,079 | 10/10 |
| HandUp frontal → Sueñaletras | 1/10 | 4/10 | 7/10 | 0,067 | 10/10 |
| Ambas direcciones, agrupadas | 3/20 | 9/20 | 14/20 | 0,082 | 20/20 |
| Entrenamiento en ambas → dos GIF «horas» | 0/2 | 0/2 | 1/2 | 0 | 1/2 |

Sobre las diez consultas frontales de HandUp, SLI congelado quedó en 2/10, 6/10 y 8/10. El DTW previo acertó 3/10 en Top-1. SIGNALIS acertó 6/10 sobre el video original completo de HandUp con su propio lector. V6.2 y el candidato RGB histórico resolvieron un vocabulario de LSA64 y carecen de una evaluación emparejada en estas diez alternativas. [Referencias previas](../../encoder/README.md)

En **dos horas** el detector corporal dejó sin pose los 59 cuadros examinados. En **tres horas** los 43 tuvieron muñeca, codo y hombros utilizables. Se eligieron doce parches de 27–29 píxeles de lado. El clasificador eligió seis entre diez y puso al tres en cuarto lugar. Al restringir las opciones a dos y tres, acertó 1/2; el otro caso terminó en abstención. La precisión condicional fue 1/1 en binaria y 0/1 entre diez. La cobertura cubre la mitad del pequeño banco en ambas comparaciones. En estas mismas dos tomas SLI también logró 1/2 en binaria y 0/2 entre diez, pero puso tres en segundo lugar. SIGNALIS se abstuvo en ambas. [Diagnóstico de pose](observabilidad.json) · [Referencias de horas](../referencias/README.md)

| Entrada | Aciertos entre diez en los 20 aislados | Aciertos 2/3 en horas | Aciertos entre diez en horas |
|---|---:|---:|---:|
| Parche alrededor de la muñeca | 3/20 | 1/2 | 0/2 |
| Borrado central aproximado | 3/20 | 1/2 | 0/2 |
| Región desplazada | 6/20 | 1/2 | 0/2 |
| Fotograma estático | 4/20 | 1/2 | 0/2 |
| Permutación temporal | 3/20 | 1/2 | 0/2 |
| Inversión temporal | 3/20 | 1/2 | 0/2 |
| Blanco o máscara sin RGB | 0/20 | 0/2 | 0/2 |
| Donante de otra cantidad | 1/20 | 0/2 | 0/2 |
| Duración y fracción con pose | 2/20 | 1/2 | 0/2 |

Las manos de los GIF ocupan pocos píxeles y en uno faltó la detección del cuerpo completo. La ventaja del recorte desplazado en los veinte aislados marca un problema adicional de atribución al contenido manual. Borrar todo el cuadrado central elimina además píxeles de contexto y puede dejar partes de la mano. La evidencia no justifica reemplazar a los reconocedores previos ni atribuir al ensayo traducción de duración o de oraciones. Una intervención independiente sería medir la misma distinción en producciones de mayor resolución con anotaciones del intervalo y la región de la seña, antes de usar otra representación o de proponer inferencia en cámara. Se conservaron cerrados los cuatro GIF pronominales de confirmación.

El encoder congelado tiene 22.056.576 parámetros. Codificar los recortes reales y los dos espaciales de control tomó en total 15,20 s para los diccionarios y 0,92 s para los dos GIF con dos hilos de PyTorch. Pico de memoria del proceso durante estos últimos 446,72 MiB. La extracción de pose y recortes, con decodificación, tomó 11,61 s y 1,31 s respectivamente. Comparar las doce observaciones del GIF elegible contra las veinte plantillas reales tomó 0,53 ms en una ejecución. Se utilizó todo el clip para la selección por elevación de muñeca. Ninguno de estos tiempos mide latencia en cámara. Los costes de inicialización y de disco pueden variar según entorno.

## Reproducción

Desde este directorio, asignar PRIV a un espacio privado, NUM a research/numerales del commit 2bc657cb68257e1bbffeaa232c9e02c3cbf2d968, VISION a Python 3.12 con MediaPipe 0.10.21, OpenCV Contrib 4.10.0.84 y numpy 1.26.4, y DINO al intérprete con torch 2.5.1+cpu y transformers 4.46.3. El recorte frontal de HandUp requiere FFmpeg 7.1.5 para reproducir el hash del video derivado. Los pesos corresponden a la revisión publicada de DINOv2-small. [Pesos identificados por commit](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) · [Código y hashes congelados antes de la puntuación](premedicion.sha256) · [Originales y recortes](huellas_numerales.json)

```bash
sha256sum -c premedicion.sha256
python "$NUM/referencias_numericas/adquirir.py" "$PRIV/raw"
python preparar.py "$PRIV/raw" "$PRIV"
python ../fuente.py "$PRIV/manifest.json" "$PRIV/horas" --phase development
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$VISION" recortes.py dictionary "$PRIV/diccionario" "$PRIV/crops"
"$VISION" recortes.py hours "$PRIV/horas" "$PRIV/crops"
"$DINO" codificar.py dictionary "$PRIV/model" "$PRIV/crops"
"$DINO" codificar.py hours "$PRIV/model" "$PRIV/crops"
python medir.py "$PRIV/crops" "$PRIV/resultado.json"
"$VISION" auditar_pose.py "$PRIV/horas" "$PRIV/observabilidad.json"
```

La repetición independiente de la puntuación sobre los mismos embeddings produjo las mismas clasificaciones y coincidieron los resultados por toma y por clase. SHA-256 de la serialización JSON de experiments con claves ordenadas y separadores compactos: bb6c24a477cc13309a373ffaf62edf776b63a2be6b9d951f0dcede0312c2e5b2. Los tiempos no forman parte de ese hash. El ensayo usa el modelo corporal completo de MediaPipe, detector 9ba9dd3d42efaaba86b4ff0122b06f29c4122e756b329d89dca1e297fd8f866c y modelo de puntos e9a5c5cb17f736fafd4c2ec1da3b3d331d6edbe8a0d32395855aeb2cdfd64b9f.
