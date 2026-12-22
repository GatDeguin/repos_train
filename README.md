# repos_train · LSA Training Data Hub

Catálogo versionado y acceso bajo demanda para investigación de Lengua de Señas Argentina. **No contiene un espejo de los videos ni del HDF5**. Los binarios permanecen en sus fuentes públicas; el repositorio conserva índices, particiones, herramientas de acceso y controles de integridad.

- LSA64: 3.200 poses NPY indexadas por SHA de blob Git; clases 01–64, sujetos 01–10 y cinco repeticiones. Train 1–6, dev 7–8, test 9–10 (banco histórico de desarrollo; no implica independencia frente a pesos de terceros). Videos Full HD originales: archivo oficial (1,9 GB). Para RGB, descargar el ZIP una vez a un caché local y extraer por ID.
- LSA-T: 8.459 muestras de la versión actual; GloSL `2d50746aac2d6640a5d955e26264424b93401a28`, partición por episodios 6747/898/814. Archivos .pose y MP4 individuales, texto de referencia desde el CSV original. No confundir .pose 543 con H553 ni con H5 oficial.
- Fuente y licencias: [LSA64](https://facundoq.github.io/datasets/lsa64/), [LSA-T](https://midusi.github.io/LSA-T/), [GloSL](https://huggingface.co/datasets/pedroodb/glosl-lsat). Consultar `docs/catalog/sources.json`. Las licencias de LSA64 publicadas por Quiroga y MIDUSI difieren respecto de derivados; evitar republicarlos. Los datos LSA-T no están cubiertos por la licencia MIT del código. La autorización a GloSL no se presume transferible. No usar con fines comerciales sin autorización.

## Traducción experimental de LSA continua

El [módulo SLT-LSA](tools/slt_lsa/README.md) integra video, manos, rostro y movimiento con el catálogo y las poses T73D. Incluye entrenamiento, inferencia local, controles y revisión de frases. La evaluación detectó errores críticos de significado. Se mantiene fuera de producción. Ver los [resultados iniciales](research/SLT_MULTIMODAL_RESULTS.md), la [segunda serie con contrastes](research/SLT_TRAJECTORY_RESULTS.md), la [ampliación a 2.474 clips](research/SLT_SEMANTIC_RESULTS.md) y la [prueba de localización en 198 clips](research/SLT_LOCALIZATION_RESULTS.md). La [quinta serie con 6.744 clips de entrenamiento](research/SLT_UNITS_RESULTS.md) evalúa unidades visuales recurrentes y mide el efecto de intercambiar las señales de dos clips.

La [V6 con GNM Prediction](research/SLT_V6_RESULTS.md) compara tres variantes sobre videos de LSA-T y evalúa negaciones y preguntas. Los controles no confirman una ventaja de GNM. Consultar la [guía de verificación y uso experimental](tools/slt_lsa/README.md#slt-lsa-v6).

La [V7](research/SLT_V7_RESULTS.md) estudia la negación, el contenido de las preguntas y la dependencia visual. Se compararon cinco variantes con V6-B original y con signos. La prueba filtrada detectó cero contrastes estrictos resueltos entre 39 pares. La [guía de V7](tools/slt_lsa/README.md#slt-lsa-v7) permite comprobar el resultado y ejecutar los modelos experimentales.

La [V8](research/SLT_V8_RESULTS.md) incorpora preentrenamiento de movimiento, composición y soporte visual para el español. Los 39 pares principales y los 32 de reserva no registraron aciertos semánticos completos. Sigue habilitada únicamente para investigación. Ver la [guía de V8](tools/slt_lsa/README.md#slt-lsa-v8).

La [V9](research/SLT_V9_RESULTS.md) distingue dos referentes de entrenamiento y reproduce también su inversión deliberada. No se confirmó el cambio de significado en prueba ni en reserva. Se conserva la abstención por defecto. Ver la [guía de V9](tools/slt_lsa/README.md#slt-lsa-v9).

La [V10](research/SLT_V10_RESULTS.md) entrena detectores temporales en cuatro niveles, conserva o descarta cambios según desarrollo y audita la traducción con videos reales y controles de movimiento. El [ciclo reproducible](tools/slt_lsa/README.md#slt-lsa-v10) deja desactivada la salida pública.

La [V11](research/SLT_V11_RESULTS.md) mejora la reconstrucción de español cuando conoce las palabras y sus funciones. Desde el video sigue sin recuperar los cambios de significado. La [guía de V11](tools/slt_lsa/README.md#slt-lsa-v11) permite verificar los resultados, reproducir el entrenamiento y probar la cámara en modo de investigación.

La [V12.1](research/SLT_V12_RESULTS.md) mide las relaciones recuperadas desde el video y agrupa las emisiones con tramos repetidos. La variante por acuerdo recupera 160 relaciones frente a 88 de V11, con más falsas negaciones y preguntas. El panel de 78 clips da cero aciertos de 184 en V12-A. La [interfaz experimental](tools/slt_lsa/README.md#slt-lsa-v12) devuelve eventos y mantiene el texto desactivado.

La [V13](research/SLT_V13_RESULTS.md) mide negación y pregunta por separado. En negación ordena correctamente 497 de 745 pares internos. La decisión por clip no alcanza el objetivo y el alcance de la marca sigue abierto. La [guía de V13](tools/slt_lsa/README.md#slt-lsa-v13) permite reproducir la prueba histórica.

**[SLT-LSA V21](research/SLT_V21_RESULTS.md).** El [bucle de traducción](tools/slt_lsa/README.md#slt-lsa-v21) entrena y compara cinco candidatos. La red seleccionada falló en las 134 tomas históricas. El control posterior por emisión detiene el reajuste y mantiene la salida desactivada.

**[SLT-LSA V20](research/SLT_V20_RESULTS.md).** El [experimento de referencia temporal y contenido](tools/slt_lsa/README.md#slt-lsa-v20) compara el mismo tema en el programa actual y el siguiente. La postura local explica más aciertos en seis anuncios que el desplazamiento. Falta demostrar qué movimiento cambia el sentido.

**[SLT-LSA V19](research/SLT_V19_RESULTS.md).** El [comparador de pares](tools/slt_lsa/README.md#slt-lsa-v19) distingue tres fórmulas con 92,86 % de exactitud equilibrada en dos extracciones. Sólo detecta uno de ocho cambios de contenido. Continúa como experimento sin salida de texto.

**[SLT-LSA V18](research/SLT_V18_RESULTS.md).** El [visor y el detector de investigación](tools/slt_lsa/README.md#slt-lsa-v18) comparan el efecto del movimiento en tomas con y sin marca de negación. No se logró atribuir un cambio de significado a una trayectoria. Se conserva V17 como referencia.

**[SLT-LSA V17](research/SLT_V17_RESULTS.md).** El [diagnóstico temporal](tools/slt_lsa/README.md#slt-lsa-v17) estabiliza trayectorias y propone tramos candidatos en tomas individuales. La localización del significado sigue abierta.

**[SLT-LSA V16](research/SLT_V16_RESULTS.md).** Se compararon trayectorias, generación por fragmentos y repetición desde MP4 de tomas individuales. La [interfaz de investigación](tools/slt_lsa/README.md#slt-lsa-v16) mantiene desactivada la traducción.

**[SLT-LSA V15](research/SLT_V15_RESULTS.md).** La [interfaz experimental](tools/slt_lsa/README.md#slt-lsa-v15) comprueba el movimiento de una persona por toma. El [detector por ventanas](research/SLT_V15_PROTOCOL.md) y la [generación de español](research/SLT_V15_TEXT_PROTOCOL.md) se evalúan por separado.

**[SLT-LSA V14](research/SLT_V14_RESULTS.md).** La [interfaz de investigación](tools/slt_lsa/README.md#slt-lsa-v14) trabaja exclusivamente con una persona señando por toma. Los casos dudosos se excluyen antes de entrenar. El [protocolo](research/SLT_V14_PROTOCOL.md) conserva los grupos de emisión e incorpora una [prueba de dirección temporal](research/SLT_V14_DIRECTION.md).

## Uso

Interfaz Pages: https://gatdeguin.github.io/repos_train/ (requiere habilitar Pages en Settings → Pages → Source: GitHub Actions, si aún no está habilitado).

```bash
python tools/train_data.py list --dataset lsa64 --split train --limit 12
python tools/train_data.py fetch --dataset lsat --split train --kind pose --query agua --limit 20 --out cache
python tools/train_data.py fetch --dataset lsa64 --split train --kind pose --limit 64 --seed 42 --out cache
python tools/train_data.py fetch --dataset lsa64 --split train --kind video --limit 12 --lsa64-zip /ruta/lsa64_raw.zip --out cache
```

El cliente usa solo Python estándar y funciona en Python 3.14. Para leer NPY instalar NumPy; para .pose, pose-format (validar versión por plataforma). Los datos originales de LSA64 se descargan desde su fuente oficial, no se convierten automáticamente. Para el corpus completo usar `--all` explícito, con `--split train` (o dev/test para evaluación). La recuperación de cada muestra registra SHA-256 local; los NPY también se comparan con SHA-1 de blob Git del catálogo. La revisión de Hugging Face se fija en la URL; SHA-256 local no es una suma independiente publicada. No se eligen automáticamente los datos de evaluación para entrenamiento.

### Acceso de agentes
- `docs/catalog/lsa64.json`: catálogo completo, esquema compacto.
- `docs/catalog/lsat.json`: índice reducido generado por CI, sin transcripciones ni medios duplicados.
- `docs/catalog/sources.json`: contratos y URLs versionados.
- `docs/catalog/shard-index.json`: índice compacto con hashes, rangos de IDs y rutas de bloques de hasta 128 registros. Cada bloque se puede leer directamente con GitHub o HTTP sin recuperar el catálogo completo.
- `requests/batch.json`: solicitud de lote. El workflow *Fetch research batch* se ejecuta al cambiar este archivo (o manualmente); solo fuentes permitidas, máximo 128 poses, artefacto temporal de 1 día. Las descargas de video son directas/locales para evitar un espejo público.
- El workflow *Audit & deploy catalog* valida los índices, intenta recuperar una pose real de cada fuente y publica Pages si se ha habilitado.

## Citas

Ronchetti et al., LSA64: An Argentinian Sign Language Dataset, CACIC 2016. Dal Bianco et al., LSA-T: The First Continuous Argentinian Sign Language Dataset for Sign Language Translation, IBERAMIA 2022, DOI 10.1007/978-3-031-22419-5_25. GloSL: documentación de la versión fijada. Los identificadores, formatos y particiones son contratos, no una afirmación de calidad semántica. No se realizó entrenamiento ni se modificó V6.2.
