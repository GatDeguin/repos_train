# Saludos y polaridad en tres diccionarios de LSA

Ejecución de desarrollo del 5 de diciembre de 2026 (Argentina). Las fuentes vinculan cada entrada de diccionario con su video y su significado. Se usaron 24 archivos audiovisuales distintos. Las pruebas usan 13 consultas en total, de las cuales cuatro pertenecen a la prueba principal de polaridad. Se conservaron las reservas y los pesos de producción. Los resultados de los experimentos comparan las mismas consultas entre modelos. Los denominadores de las tres pruebas corresponden a tareas distintas.

## ¿Se reconoce una negación en otro predicado y otra fuente?

En Cuaderno hay tres pares afirmativo/negativo para los predicados entender, gustar y hay/estar/tener. Para predecir «entender» el ajuste excluye ambos ejemplos de entender. Para predecir «gustar» excluye ambos ejemplos de gustar. Cada ajuste usa cuatro videos. Las cuatro consultas se distribuyen entre UNCuyo y HandUp. Cada fuente aporta una afirmación y una negación, y cada predicado aparece con las dos polaridades. La sonda recibe posiciones y máscaras sin nombres de archivo, píxeles de los rótulos ni español. Las alternativas de T52 y T116 se proporcionaron sólo en la comparación de selección forzada.

| Consulta en desarrollo | Fuente | Geometría temporal | Con recuperación facial |
|---|---|---|---|
| Entender | UNCuyo | Negativa | Afirmativa |
| No entiendo | HandUp | Negativa | Negativa |
| Gustar | HandUp | Afirmativa | Afirmativa |
| No gustar | UNCuyo | Afirmativa | Afirmativa |

| Condición | Geometría temporal | Con recuperación facial |
|---|---:|---:|
| Video original | 2/4 | 3/4 |
| Estático | 2/4 | 2/4 |
| Invertido | 2/4 | 2/4 |
| Barajado | 3/4 | 3/4 |
| Otro video del mismo predicado con sentido contrario | 2/4 | 1/4 |
| Duración y máscaras sin geometría, clasificador propio | 3/4 | 3/4 |
| Vacío y máscara sin geometría en la sonda | 0/4 emitidos en cada uno | 0/4 emitidos en cada uno |

El ajuste por recorte se decidió tras detectar ausencias de geometría facial en desarrollo. En los dos GIF de UNCuyo, el recorte centrado en la nariz y proporcionado a los hombros recuperó la cara en cuatro cuadros adicionales (34/104 a 38/104). En las cuatro consultas, cubrió 113/181 cuadros frente a 109/181 y conservó todos los ya detectados. La extracción completa con rescate tardó 7,15 segundos para esos 181 cuadros. El tiempo mediano de puntuación por clip fue 5,4 ms. Son mediciones por archivo. La selección no verificó funcionamiento con cámara física.

La sonda con recorte acertó un par completo de dos, con cobertura 4/4, precisión condicional 3/4 y macro-F1 de 0,733. La cifra por fuente fue 2/2 para HandUp y 1/2 para UNCuyo. La afirmación errónea ante «no gustar» es una inversión crítica. El acierto al barajar los cuadros y el del clasificador de duración/visibilidad impiden atribuir la mejora al orden de la seña. Hay una sola pareja por predicado, una sola fuente de ajuste y una interacción entre fuente y predicado que este diseño no resuelve. La identidad de los señantes carece de verificación independiente.

Los dos T52 congelados acertaron 1/4 y 2/4 en selección de polaridad. Ninguno incluyó el predicado correcto en su generación libre (0/4). T116 eligió siempre la afirmativa (2/4). Frente a los cuatro rótulos españoles de origen, T52-511203 y T52-511204 obtuvieron, respectivamente, chrF++ de 5,66 y 5,95; WER de 216,7 % y 283,3 %; CER de 176,5 % y 223,5 %; BLEU de 0 y 0; BERTScore-F1 de 0,714 y 0,711, sin reescalado. WER y CER incluyen inserciones y pueden superar el 100 %. La referencia contiene seis palabras en total. Estos índices comparan texto con rótulos de diccionario. El predicado y su polaridad ofrecen un criterio más directamente verificable aquí. Las fuentes no dan un inventario de referentes, hechos ni omisiones para oraciones completas.

## Dos ensayos de saludos

1. Se aprendieron tres prototipos aislados de HandUp, día, tarde y noche. Se compararon con «buenos días», «buenas tardes» y «buenas noches» del Cuaderno. La distancia de clip entero y la búsqueda de un subintervalo por DTW acertaron 1/3 (macro-F1 0,167, cobertura 3/3). Ambos clasificaron las tres consultas como día. Los controles estático, barajado e invertido dieron 1/3. Con vacío o máscara sin coordenadas se registraron tres abstenciones. Ambos T52 acertaron 1/3 en selección forzada y omitieron la franja en 3/3 generaciones libres. Los tres pares de vectores objetivo T116 fueron idénticos en su vocabulario de factores, por lo que se registraron tres empates. La puerta de paso al banco Conecta quedó cerrada.
2. Se cambió la pregunta a reconocer si una expresión corresponde a un saludo con franja temporal. Cuaderno aportó tres positivos y dos usos de «salud» como negativos. Las seis nuevas consultas de HandUp fueron tres saludos horarios, «chau», «de nada» y «hola». Se utilizó la vista frontal del montaje que ofrece la fuente, con recorte fijo. El modelo de clip completo llamó positivas a las seis y el localizador llamó negativas a las seis. Ambas puntuaciones fueron 3/6 (macro-F1 0,333, cobertura 6/6). Duración y visibilidad dieron 4/6. Ambos T52 clasificaron 3/6 en la selección forzada binaria y acertaron 1/6 en la selección entre seis expresiones. T116 acertó 1/6 en la binaria y 0/6 en la elección exacta. Los tres saludos del primer desarrollo se reutilizaron aquí sólo en entrenamiento.

En los tres ensayos se ejecutaron V6.2 estable y el candidato histórico RGB sobre las trece consultas, con el lector de video y los detectores originales de V6.2, en un entorno aparte con MediaPipe 0.10.32. Ambos emitieron una de sus 64 clases en 13/13. Ninguna de las expresiones de referencia está en ese vocabulario y los aciertos textuales exactos fueron 0/13 en Top-1, 3 y 5. Esa incompatibilidad impide medir la precisión de esos clasificadores en elegir entre las polaridades. Las etiquetas aisladas de LSA64, el listado de frases del diccionario y las alternativas de T52 representan tareas diferentes.

## Evidencia y reproducción

Los JSON de protocolos documentan cada decisión anterior a su evaluación. Los JSON de resultados conservan predicciones, denominadores, métricas, controles y tiempos. Las entradas públicas se identifican mediante enlaces de procedencia, commit cuando corresponde y SHA-256. El propio repositorio de la UNCuyo documenta la producción del diccionario. [Anuncio de la Facultad de Educación](https://educacion.uncuyo.edu.ar/mas-de-cuatro-mil-videos-del-primer-diccionario-digital-de-lengua-de-senas-argentina-estan-disponibles-on-line)

La auditoría de identidad de los archivos detectó 27 apariciones de 24 archivos distintos. Las tres coincidencias exactas corresponden a la reutilización declarada de Cuaderno. Se compararon además 12 resúmenes visuales por archivo, considerando inversión temporal y espejo. Los pares con mayor parecido no idéntico están registrados en auditoria_copias.json. Compartir escenografía o persona puede elevar ese parecido. No se certifica independencia por persona o sesión.

Las órdenes siguientes parten de una carpeta privada que contiene una copia de estos scripts. VISION señala al intérprete de MediaPipe 0.10.21 con OpenCV y Pillow. El intérprete V62PY tiene MediaPipe 0.10.32, OpenCV, PyTorch y safetensors. BLAS se fijó a un hilo para la puntuación principal. Los pesos privados no acompañan esta entrega.

```sh
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python adquirir.py media HandUp Cuaderno
"$VISION" extraer.py media poses HandUp Cuaderno
python evaluar.py poses dev.json --dev Cuaderno
python prefijo_adquirir.py prefijo_media
"$VISION" prefijo_extraer.py prefijo_media prefijo_poses
python prefijo_evaluar.py prefijo_poses prefijo_dev.json
python neg_fuentes.py neg_media
"$VISION" neg_extraer.py neg_media neg_poses
python neg_evaluar.py neg_poses neg_resultado.json
"$VISION" recorte_cara.py neg_media neg_poses recorte_poses recorte_cobertura.json
python neg_evaluar.py recorte_poses recorte_resultado.json
"$VISION" auditar_copias.py . auditoria_copias.json
"$V62PY" v62_muestras.py . "$ARCHIVOS_V62/LSA64_V6_2" v62_poses
for x in franja saludo polaridad
do
  "$V62PY" v62_score.py "$ARCHIVOS_V62" "v62_poses/$x.json" v62_poses "v62_$x.json" "$x"
done
```

Las siguientes órdenes usan el código congelado del proyecto. CODE52 contiene tokenizer.py, visual.py, net_numpy.py y run.py. WEIGHTS52 contiene los checkpoints con sus digests y text.model. PROJECT116 es el checkout con research/ y tools/ y ADAPTER116 contiene external_scoring.py. CHECKPOINT116 identifica la réplica T116 con SHA-256 103b30f14157bb1479ff56925a5e8b6128650120ddb4a57001f531bc9766f133. Se requiere pose-format en el entorno T116. El script de textos requiere sacrebleu. BERTPY incluye bert-score y transformers y MBERT contiene la revisión local del modelo indicada en texto_bert.json.

```sh
python referencias.py poses/Cuaderno "$CODE52" "$WEIGHTS52" "$PROJECT116" "$ADAPTER116" "$CHECKPOINT116" referencias.json
python prefijo_referencias.py prefijo_poses "$CODE52" "$WEIGHTS52" "$PROJECT116" "$ADAPTER116" "$CHECKPOINT116" prefijo_referencias.json
python neg_referencias.py neg_poses "$CODE52" "$WEIGHTS52" "$PROJECT116" "$ADAPTER116" "$CHECKPOINT116" neg_referencias.json
python neg_referencias.py recorte_poses "$CODE52" "$WEIGHTS52" "$PROJECT116" "$ADAPTER116" "$CHECKPOINT116" recorte_referencias.json
python texto_metricas.py . "$CODE52" "$WEIGHTS52" pares.privados.json texto_metricas.json
"$BERTPY" bert_T52.py "$MBERT" texto_bert.json pares.privados.json
```

Las métricas de rango Top-3/5 cubren todas las opciones en las pruebas de dos o tres clases cuando se emite una predicción. Las cifras de cámara y evaluación histórica de LSA64 se reservan para sus propios protocolos. Los videos, imágenes, geometría, predicciones textuales libres y pesos quedan fuera del paquete.

## Próxima intervención

La fuente lingüística de Moretti Sapei sitúa un contraste singular/plural del predicado asociado a «intérprete» en dos pasajes de una misma obra. La reduplicación corresponde al clasificador predicativo. Es una oportunidad para enfrentar dos proposiciones naturales con la anotación de la autora. Los enlaces institucionales identifican la obra y la publicación. Esta ejecución no obtuvo una copia descargable del video desde esos enlaces ni midió el contraste. Una validación posterior necesita además otra grabación documentada y ejemplos que permitan atribuir el efecto a la relación o al predicado antes de abrir una reserva. [Publicación](https://doi.org/10.5281/zenodo.7956672) · [Biblioteca del Congreso de la Nación](https://bcn.gob.ar/lectura-accesible/mujeres-sordas-empoderadas)
