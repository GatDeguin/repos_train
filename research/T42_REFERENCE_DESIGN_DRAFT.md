# T42 — Referencia de poses a texto libre

**Estado: DISEÑO NO EJECUTADO Y NO CONGELADO.**

Este documento prepara la continuación de T41. No registra entrenamiento, pesos nuevos, rendimiento, costo ni resultados lingüísticos. T42 se decidirá después de analizar T41; la elección de representación no utilizará sus resultados DEV. La referencia propuesta es una adaptación reproducible del código de los autores, no una réplica exacta del artículo ni una reproducción de sus cifras.

## 1. Referencia verificable

Código: [`pedroodb/slt_models_tryout`](https://github.com/pedroodb/slt_models_tryout/tree/f34b97b0d1a0ff8c88bad4a4c996dbc4c2b9bb3f), commit **`f34b97b0d1a0ff8c88bad4a4c996dbc4c2b9bb3f`**. Archivos examinados: `src/KeypointsTransformer.py`, `src/LightningKeypointsTransformer.py`, `src/Translator.py`, `src/WordLevelTokenizer.py`, `src/helpers.py` y `src/config/LSAT.json`. El README declara código experimental sin mantenimiento, dependencias sin fijar y rutas locales.

Artículo: Dal Bianco y colaboradores, *Gloss-free Argentinian Sign Language Translation with pose-based deep learning models*, CACIC 2024. [PDF oficial de UNLP](https://sedici.unlp.edu.ar/bitstream/handle/10915/176192/Documento_completo.pdf-PDFA.pdf?isAllowed=y&sequence=1).

| Elemento | Artículo de 2024 | Código público fijado |
|---|---|---|
| Puntos de entrada | 543: cuerpo, cara y manos | Configuración LSA: cuerpo y manos; 75 puntos, `xy` |
| Proyección de poses | Tres convoluciones `1×1` | Dos convoluciones `1×1` |
| Dimensión oculta | 256 | 128 |
| Capas encoder / decoder | 2 / 6 | 4 / 2 |
| Dropout | 0,2 | Transformer: 0,2; codificaciones posicionales: valor predeterminado 0,1 |
| Generación | Greedy y beam de 32 | Implementaciones greedy y beam; configuración de hasta 80 tokens |
| Receta de datos | No demuestra identidad con nuestra partición | Configura 200 cuadros y `SAMPLE_RATE=5`; el significado del muestreo depende de un transform externo |

No se verificó un checkpoint PyTorch de traducción LSA compatible. No hay releases en el repositorio revisado. La presencia de `model.h5` junto a notebooks de LSA64 no identifica pesos de este traductor. T42 partiría de inicialización nueva; no se atribuirán pesos preentrenados inexistentes.

## 2. Pregunta del experimento

¿Un encoder-decoder pequeño aprende a generar texto español desde poses LSA y mejora sobre un modelo que sólo recibe las mismas máscaras y señales temporales?

El predictor recibirá el clip y producirá una secuencia libre desde BOS. No recibirá la referencia, preguntas ni opciones durante la inferencia. El entrenamiento con traducciones completas no supone una correspondencia seña=palabra ni introduce reglas por palabra. La exactitud bajo teacher forcing no será el resultado principal.

## 3. Requisitos de validez

- **Datos y particiones:** conservar revisión GloSL `2d50746aac2d6640a5d955e26264424b93401a28`, hashes y cohorte común admitida de T41; FIT para ajustar parámetros y tokenizador, CAL para seleccionar, DEV sólo después de congelar. No adquirir ni evaluar poses TEST.
- **Texto:** recuperar la traducción completa de la anotación fijada. Ajustar el vocabulario exclusivamente en FIT. Reportar palabras desconocidas; no eliminarlas del denominador de evaluación.
- **Máscaras explícitas:** distinguir un cuadro real con puntos faltantes del padding. No usar `sum(features)==0` para inferir longitud: esa regla del código público convertiría el control sin coordenadas en padding y también puede confundir coordenadas que se cancelan.
- **Causalidad textual:** usar máscara causal en entrenamiento y generación del decoder. BOS/EOS/PAD deben tener funciones distintas. No truncar targets silenciosamente ni perder EOS; si el límite propuesto no cubre FIT, resolverlo antes de congelar. Conservar referencias completas al evaluar.
- **Comparación:** mismos IDs, orden de ejemplos, presupuesto de actualizaciones, tokenizador, arquitectura del decoder y política de selección en ambos brazos. No sustituir clips fallidos ni reducir FIT silenciosamente por tiempo.
- **Representación:** fijar vista y normalización antes de la evaluación DEV. No elegirlas por los aciertos de T41 en DEV. Cualquier decisión basada en CAL se registrará como selección sobre desarrollo.
- **Privacidad:** inferencia local; ninguna llamada a un LLM externo para traducir o ampliar etiquetas. Los datos originales y captions completos no se incluirán en un repositorio o artefacto público.

## 4. Propuesta inicial, pendiente de congelar

La arquitectura de referencia sería el Transformer del código fijado: proyección por dos capas `1×1`, dimensión 128, 8 cabezas, feed-forward de 2048, encoder de 4 capas y decoder de 2. La propuesta adapta la entrada a los **104 puntos `xy` normalizados y sus máscaras** de nuestro pipeline, con máscara temporal independiente. Este cambio frente a los 75 puntos del autor quedará declarado. No se incorporará profundidad estimada como medición común.

Se propone `physical16` como vista inicial por su reloj físico explícito. Su viabilidad se medirá sólo con FIT; esta propuesta no depende de DEV. Si el presupuesto obliga a otra configuración, se documentará y congelará antes de evaluar. No se mezclará ese cambio con una afirmación de reproducción exacta.

Se propone el tokenizador por palabras del código público, con normalización Unicode NFC, espacios normalizados y conservación de mayúsculas, acentos y puntuación. Los tokens especiales estarán reservados fuera del texto. Es una referencia de vocabulario limitado: la cobertura OOV se reportará. Subpalabras o un LM preentrenado serían cambios posteriores, no supuestos de este ensayo.

La propuesta usa Adam con tasa `1e-4`, generación greedy hasta EOS o 80 tokens y registro de salidas que alcanzan el límite sin EOS. Batch efectivo, acumulación, semillas y número de actualizaciones se fijarán después de medir throughput en FIT. No hay todavía estimación de tiempo ni memoria verificada.

### Brazos y comparadores

| Comparador | Papel |
|---|---|
| Visual entrenado | Entrada de coordenadas, máscaras y señales temporales declaradas |
| Cero entrenado | Misma arquitectura y presupuesto; coordenadas anuladas, mismas máscaras, duración y longitud. Comparador obligatorio del aporte visual |
| Cero aplicado al modelo visual | Diagnóstico de dependencia durante inferencia; no reemplaza el control entrenado |
| Frecuencia / LM | No es requisito un tercer modelo en T42. El brazo cero ya aprende un prior textual condicionado por información no geométrica. Si se incorpora una referencia sólo textual, deberá entrenarse sólo en FIT, quedar fijada antes de DEV y evaluarse generando sin referencia; no se presentará un ranking de palabras como traducción |

Selección propuesta: menor entropía cruzada de tokens válidos en CAL, con empate resuelto por el checkpoint anterior; política idéntica por brazo. Las salidas libres de CAL se conservarán como diagnóstico. No se ajustarán beam, longitud ni penalizaciones después de ver DEV.

## 5. Evaluación que debe fijarse antes de ejecutar

Las configuraciones siguientes son propuestas concretas. La versión exacta de la biblioteca y sus firmas se verificarán y fijarán en el manifiesto de ejecución antes de congelar el protocolo.

| Métrica | Configuración propuesta |
|---|---|
| chrF2 de corpus | Orden de caracteres 6; orden de palabras 0; beta 2; sin minúsculas; sin contar espacios; `eps_smoothing=False`; una referencia por clip |
| BLEU-4 de corpus | Tokenización `13a`; sensible a mayúsculas; suavizado exponencial; `effective_order=False`; una referencia; escala 0–100 |
| WER de corpus | Unicode NFC y espacios normalizados; tokens separados por espacios; sensible a mayúsculas y puntuación; suma de sustituciones, inserciones y borrados dividida por el total de palabras de referencia; conservar valores mayores de 100% |

No promediar BLEU o WER por frase para sustituir las métricas de corpus. Reportar además resultados por grabación, agregado macro de grabaciones, OOV, longitud generada, emisiones vacías, repetición y frecuencia de límite sin EOS. Comparar los brazos sobre los mismos clips; intervalos agrupados por grabación, si se calculan, serán descriptivos porque DEV ya fue utilizado. Conservar salidas literales y hashes de pesos/configuración para auditoría.

## 6. Límites de la interpretación

GloSL LSA-T contiene noticias e información de CN Sordos con traducciones por subtítulos. Sus particiones actuales separan episodios; el dataset original utilizó otra partición. No comparar directamente las cifras históricas con T42. Fuentes: [tarjeta GloSL](https://huggingface.co/datasets/pedroodb/glosl-lsat/blame/main/README.md) y [documentación original LSA-T](https://midusi.github.io/LSA-T/).

Un único slot de pose no certifica identidad física del señante ni generalización a señantes nuevos. El objetivo operativo sigue siendo un solo señante. Un resultado sobre el DEV reutilizado no demuestra traducción semántica robusta, generalización fuera de noticias, funcionamiento con webcam ni streaming. Mejor chrF/BLEU/WER frente al control sería evidencia de aporte visual a la generación en esta cohorte; necesita análisis de salidas para distinguir afirmaciones correctas de texto plausible.

## 7. Próxima acción concreta

Después de analizar T41, preparar un lote determinista de **FIT** para medir carga, memoria, ejemplos/segundo y tiempo por actualización del modelo propuesto. Incluir un forward/backward y generación greedy; excluir CAL, DEV y TEST de esta medición de capacidad. Con esos datos, fijar presupuesto, batch, semillas, dependencias y límites de secuencia, y recién entonces congelar el protocolo T42. Un ensayo corto de capacidad no contará como entrenamiento completo ni como mejora lingüística.
