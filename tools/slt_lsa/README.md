# SLT-LSA experimental

Traducción de secuencias de Lengua de Señas Argentina a texto en español. Se integra con el catálogo de repos_train, con el decodificador de poses de LSA-T y con las cuatro partes privadas de T73D. Los modelos previos siguen disponibles y la aplicación pública conserva su configuración.

**Estado de investigación.** Las hipótesis pueden inventar personas, cantidades, acciones o negaciones. La salida de texto de la cámara se activa solo para inspección. Consultar el [protocolo](../../research/SLT_MULTIMODAL_PROTOCOL.md) y los [resultados](../../research/SLT_MULTIMODAL_RESULTS.md).

## SLT-LSA V24

[Informe de cantidades y español](../../research/SLT_V24_RESULTS.md) · [Protocolo visual](../../research/SLT_V24_PROTOCOL.md) · [Transferencia](../../research/SLT_V24_TRANSFER.md) · [Filtro](../../research/SLT_V24_STABILITY.md) · [Intervenciones por rama](../../research/SLT_V24_PATHS.md)

Desde el paquete privado con este repositorio en `gitref` y Python 3.12 se reproducen los experimentos con poses de TRAIN y se verifican las predicciones guardadas.

```bash
source env14.sh
python -B check24.py --files-only
bash runs24/loop.sh
bash runs24/private.sh
python -B gitref/tools/slt_lsa_cli.py v24 guard
```

La orden `v24 replay` repite sólo el ensayo principal con el generador de referencia ya entrenado. El bucle incluye las extensiones posteriores. Las dos nuevas conexiones se evaluaron sobre material ya expuesto. El control final devuelve una decisión sin subtítulo.

## SLT-LSA V23

[Resultado de movimiento y español](../../research/SLT_V23_RESULTS.md) · [Contrato](../../research/SLT_V23_PROTOCOL.md) · [Continuidad](../../research/SLT_V23_REVIEW.md) · [Sensibilidad](../../research/SLT_V23_SENSITIVITY.md)

Desde la raíz privada de V23, con el repositorio en `gitref` y Python 3.12, se pueden repetir el ajuste por grupo y la intervención de los generadores congelados. El control final verifica los sellos del lector, el generador y el recuento. Para regenerar también los diagnósticos privados, consultar REPRODUCCION23.md y runs23/loop.sh.

```bash
source env14.sh
python -B check23.py --files-only
python -B gitref/tools/slt_lsa_cli.py v23 replay
python -B -m slt_lsa.v23_sensitivity
python -B -m slt_lsa.v23_transfer
python -B -m lab23.link
python -B gitref/tools/slt_lsa_cli.py v23 guard
```

El comando `v23 fit --out nuevo23` crea un ajuste separado. `v23 assess --out nuevo23` puntúa esas predicciones. El control reproducible corresponde exclusivamente al experimento sellado. El traductor permanece desactivado.

## SLT-LSA V22

[Resultados de alineación y traducción](../../research/SLT_V22_RESULTS.md) · [Protocolo](../../research/SLT_V22_PROTOCOL.md) · [Prueba de dirección](../../research/SLT_V22_DIRECTION.md)

Desde la raíz del paquete privado, con Python 3.12 y el repositorio en `gitref`, ejecutar el ciclo de cinco pliegues de TRAIN con una salida nueva. La ruta de decisión se guarda en `loop.json`. Si el generador falla, se comprueba la dirección de las marcas lingüísticas y se detiene el ajuste. Ninguna ruta activa la cámara ni consulta DEV o TEST. Los pesos previos se verifican con `replay`. La variante elástica se ensaya aparte y no modifica el generador.

```bash
source env14.sh
python -B check22.py --files-only
python -B gitref/tools/slt_lsa_cli.py v22 replay
python -B gitref/tools/slt_lsa_cli.py v22 loop --out nuevo22
python -B elastic22/run.py
python -B elastic22/controls.py
```

La coincidencia binaria se comprobó en el entorno documentado. Los sellos estrictos impiden mezclar resultados de otras versiones de bibliotecas, datos o configuraciones. Ver `REPRODUCCION22.md` para las etapas, los controles y las limitaciones.

## SLT-LSA V21

[Resultados](../../research/SLT_V21_RESULTS.md) · [Contrato](../../research/SLT_V21_PROTOCOL.md) · [Comprobación de cinco pliegues](../../research/SLT_V21_FOLLOWUP.md)

El modo recomendado es `guarded`. Compara hasta cinco candidatos, prueba el ganador en cinco particiones por grupo y registra el rechazo en `guard.json` si falta evidencia. En ese caso no ajusta con el conjunto completo ni genera hipótesis para DEV. El modo `all` reproduce el experimento original anterior a la corrección. Ambos requieren una carpeta nueva. Usar la raíz del paquete de investigación privado con el repositorio en `gitref` y Python 3.12.

```bash
source env14.sh
python -B check21.py --files-only
python -B gitref/tools/slt_lsa_cli.py v21 replay_guard .
python -B gitref/tools/slt_lsa_cli.py v21 guarded . --out control_nuevo
python -B check21.py --models
python -B check21.py --fit
```

Para entrenar y evaluar por separado, `v21 train` emite la huella de modelos para `v21 predict --stamp`. Esa segunda etapa sella las hipótesis y emite la huella para `v21 score --stamp`. En cada etapa usar la misma raíz y carpeta de salida. La opción `v21 video . --video "$MP4" --stamp "$MODELOS"` acepta exclusivamente un MP4 de DEV previamente revisado y cotejado por su contenido. La hipótesis de diagnóstico se separa del campo de subtítulo que permanece nulo. La opción `--native` rastrea todos los cuadros antes de reducir la frecuencia. La herramienta no abastece la cámara de producción. Datos y modelos se conservan en privado. Los modelos de núcleos codifican posiciones y palabras que permiten reconstruir subtítulos de ajuste.

## SLT-LSA V20

[Resultados](../../research/SLT_V20_RESULTS.md) · [Diseño inicial](../../research/SLT_V20_PROTOCOL.md) · [V20-B](../../research/SLT_V20_COMPLEMENT.md)

El detector estudia dos referencias temporales en tomas que ya contienen una de ellas. El comparador evalúa las tres particiones de cada grupo de cuatro. Se admiten sólo las tomas registradas en el paquete de investigación. Desde su raíz con el repositorio en `gitref`, para una toma central del plan identificada por la variable `A`, ejecutar

```bash
export PYTHONPATH="$PWD/gitref/tools:$PWD/gitref"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B check20.py
python -B gitref/tools/slt_lsa_cli.py v20 . --take "$A"
python -B gitref/tools/slt_lsa_cli.py v20 . --take "$A" --native
python -B check20.py --models
```

Un margen positivo favorece el programa próximo. La curva distribuye el margen entre 49 ventanas candidatas. La opción `--native` usa las poses reextraídas del video. El último comando repite los entrenamientos de V20 y V20-B y los controles de reasignación. El visor no genera traducciones. El material de investigación y las salidas por toma permanecen privados.

## SLT-LSA V19

[Resultados por pares](../../research/SLT_V19_RESULTS.md) · [Protocolo](../../research/SLT_V19_PROTOCOL.md) · [Variante V19-C](../../research/SLT_V19_CONTENT.md)

Comparador experimental para pares registrados de tomas con una sola persona visible señando. Usa poses y umbrales ajustados sin las dos emisiones consultadas. La salida informa distancia, umbral y decisión de equivalencia aproximada. No produce texto. Desde la raíz del paquete privado, con el repositorio en `gitref` y las variables `A` y `B` tomadas de una fila del plan principal, ejecutar

```bash
export PYTHONPATH="$PWD/gitref/tools:$PWD/gitref"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B check19.py
python -B gitref/tools/slt_lsa_cli.py v19 . --pair "$A" "$B"
python -B gitref/tools/slt_lsa_cli.py v19 . --pair "$A" "$B" --native
python -B check19.py --models
```

La opción `--native` lee las poses reextraídas del video completo. La última orden repite el entrenamiento, el contraste de contenido y los controles. Los datos, el visor y los pesos permanecen en la entrega privada.

## SLT-LSA V18

[Resultados y límites](../../research/SLT_V18_RESULTS.md) · [Protocolo](../../research/SLT_V18_PROTOCOL.md) · [Movimientos](../../research/SLT_V18_MOTION.md) · [Transferencia](../../research/SLT_V18_TRANSFER.md)

Detector experimental sin emisión de texto. Sólo admite las poses o videos registrados de una persona por toma completa. V18 no superó el criterio para reemplazar a V17. Para reproducir el análisis desde la raíz de la entrega privada, usar esta revisión de la rama de investigación en la subcarpeta `gitref` y las dependencias indicadas en la entrega.

```bash
export PYTHONPATH="$PWD/gitref/tools"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
INPUT=$(find held15/x -name '*.npz' | sort | head -1)
python -B gitref/tools/slt_lsa_cli.py v18 . --pose "$INPUT" --attribution
python -B check18.py
python -B check18.py --models
```

Para un MP4 aprobado, sustituir `--pose "$INPUT"` por `--video "$VIDEO"`. La opción `--native` sigue cada cuadro antes de seleccionar a 16 Hz. El puntaje global se calibra por pliegue. El máximo del conjunto puede estar presente incluso con margen negativo. En `replicas`, cada selector elige máximo y control disjunto por actividad, expresados en muestras. La otra réplica mide las caídas del margen de la toma al congelar cada región o atenuar el movimiento. Las dos posiciones de cada lista son máximo y control. Si falta control, el contraste queda sin evaluar. Las medidas de nariz y muñeca en `movement_q90` describen inversiones, velocidad y mezcla de cuadros. No constituyen traducciones ni reglas lingüísticas.

## SLT-LSA V17

[Resultados y límites](../../research/SLT_V17_RESULTS.md) · [Protocolo principal](../../research/SLT_V17_PROTOCOL.md) · [Ensayo adicional de localización](../../research/SLT_V17_LOCAL.md)

La interfaz de investigación analiza una toma completa ya admitida de un único señante. La duración de ventana es de 1,5 segundos y el paso nominal de 0,5 segundos. Se informa el intervalo que obtuvo el máximo para cada eje, incluso si el detector no reconoce la marca. El centro estimado se expresa en segundos nominales a 16 Hz. El intervalo es una hipótesis de exploración. El texto permanece desactivado.

Desde la raíz del paquete privado de V17, con Python 3.12 y las dependencias de este directorio, ajustar la ruta del proyecto.

```bash
export REPO=/ruta/repos_train
export PYTHONPATH="$REPO/tools"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
INPUT=$(find held15/x -name '*.npz' | sort | head -1)
python -B "$REPO/tools/slt_lsa_cli.py" v17 . --pose "$INPUT" --attribution
python -B check17.py
```

Para un MP4 original registrado, sustituir `--pose "$INPUT"` por `--video "$VIDEO"`. El lector alinea la selección de cuadros con el reloj de archivo. La opción `--native` aplica seguimiento a todos los cuadros antes de muestrear. En `--attribution` la primera réplica elige el tramo y la segunda mide la reducción del margen al fijar cada región. Los índices start y control son muestras a 16 Hz. En effect aparecen las dos caídas, primero la del máximo y luego la del control. Pueden ser negativas. Un control ausente indica que no hay una ventana disjunta de igual duración.

El paquete privado contiene la verificación de ambos detectores, el generador V17-T, las poses y las predicciones. `python -B check17.py --models` recalcula los resultados en una copia de trabajo. No se necesitan los MP4 para repetir la evaluación sobre las poses registradas. Los modos de diagnóstico no habilitan traducción en directo.

## SLT-LSA V16

[Resultados y decisión](../../research/SLT_V16_RESULTS.md) · [Protocolo visual](../../research/SLT_V16_PROTOCOL.md) · [Protocolo de generación](../../research/SLT_V16_TEXT_PROTOCOL.md)

V16 analiza trayectorias y V16-T explora la generación mediante fragmentos de palabras. La interfaz conserva el filtro de movimiento y restringe la ejecución a archivos revisados con un solo señante por toma. La opción `--probe` añade los márgenes experimentales y la cantidad de fragmentos generados. El texto permanece desactivado. No se habilita la cámara en vivo.

Desde la raíz descomprimida del paquete privado V16, con Python 3.12 y las dependencias de este directorio, ajustar la ruta del repositorio.

```bash
export REPO=/ruta/repos_train
export PYTHONPATH="$REPO/tools"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
INPUT=$(find held15/x -name '*.npz' | sort | head -1)
python -B "$REPO/tools/slt_lsa_cli.py" v16 . --pose "$INPUT" --probe
python -B check16.py
```

Para un MP4 original ya admitido, sustituir `--pose "$INPUT"` por `--video "$VIDEO"`. Los pesos y los archivos privados de evidencia se mantienen fuera del repositorio. El paquete incluye la generación y puntuación de V16-T, una verificación desde las poses guardadas y el detalle de reproducción. Para recalcular la parte visual se puede ejecutar lo siguiente en una copia de trabajo del paquete.

```bash
python -B -m slt_lsa.v16_train . r16 --check
python -B -m slt_lsa.v16_infer . r16
python -B -m slt_lsa.v16_score . r16
python -B -m slt_lsa.v16_infer . r16 --dev
python -B -m slt_lsa.v16_score . r16 --dev
python -B -m slt_lsa.v16_guard . r16
```

## SLT-LSA V15

[Resultados de V15 y V15-T](../../research/SLT_V15_RESULTS.md) · Se integra el control de movimiento. La traducción sigue desactivada.

Versión de investigación con [detección por ventanas](../../research/SLT_V15_PROTOCOL.md) y una [prueba de generación offline](../../research/SLT_V15_TEXT_PROTOCOL.md). Admite un solo señante por toma. El modo de calidad suma un control de movimiento sostenido a la cobertura y continuidad de V14. El control distingue el desplazamiento de las manos y el rostro del ruido de seguimiento medido al repetir una imagen. Su aprobación sólo indica que hay movimiento observable. El umbral se calibró en 16 grupos individuales. Las métricas de los modelos se calculan con decisiones forzadas, sin este filtro.

Con Python 3.12 y las dependencias de requirements.txt, ubicarse en la raíz descomprimida del paquete privado de V15. Ajustar REPO a la copia local del proyecto.

```bash
export REPO=/ruta/repos_train
export PYTHONPATH="$REPO/tools"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$REPO/tools/slt_lsa_cli.py" v15 --screen toma.mp4
INPUT=$(find work/x -name '*.npz' | sort | head -1)
python "$REPO/tools/slt_lsa_cli.py" v15 . --pose "$INPUT"
python "$REPO/tools/slt_lsa_cli.py" v15 . --pose "$INPUT" --probe
```

La primera orden es sólo para la criba previa del encuadre. Las otras admiten exclusivamente material verificado de la selección individual de TRAIN. Para repetir la extracción con un MP4 original de esa lista se puede sustituir --pose por --video. En el modo normal se informa calidad. Con --probe se obtienen márgenes experimentales y ventanas de máximo puntaje en segundos, sin texto. Un pico puede tener margen negativo. Se usa el pliegue que excluye la emisión de la toma del ajuste y la calibración del detector.

### Repetición de las mediciones

```bash
python -B -m slt_lsa.v15_train . r15 --check
python -B -m slt_lsa.v15_score . r15
python -B -m slt_lsa.v15_dev . r15
python -B -m slt_lsa.v15_score . r15 --dev
python -B -m slt_lsa.v15_text . r15/text train
python -B -m slt_lsa.v15_text_score . r15/text
python -B -m slt_lsa.v15_text . r15/text dev
python -B -m slt_lsa.v15_text_score . r15/text --dev
```

La primera orden repite el ajuste del detector y exige identidad con los pesos archivados. El texto se genera por separado y se sella antes de unir las referencias. En la orden de texto, train mide el ajuste, dev mide transferencia a las emisiones históricas apartadas y refit repite el entrenamiento con ambas semillas. Los archivos privados tienen huellas de integridad y no se sobrescriben. Para otra ejecución elegí una carpeta nueva en lugar de r15, omití --check y usá el modo fit antes de las órdenes de texto.

El control de movimiento se presenta en la interfaz experimental de V15. V14 queda intacta para replicar la comparación. Ninguno de estos comandos habilita subtítulos en la aplicación pública ni afirma operación continua en vivo.

## SLT-LSA V14

Los [resultados y controles](../../research/SLT_V14_RESULTS.md) mantienen cerrada la generación de texto. La interfaz se abstiene cuando la cobertura es insuficiente, se interrumpe el seguimiento o los rasgos no registran movimiento. Los controles experimentales conservan la decisión forzada para hacer visibles los errores.

**Ámbito vigente**. Trabajar con una sola persona señando durante toda la toma. El material con varias personas, relevos o incertidumbre queda fuera. Las secciones de versiones anteriores se conservan para reproducir resultados históricos. V14 no ejecuta seguimiento por mitades ni identifica a las personas. Los pesos de esta versión se ajustan desde cero. Los resultados anteriores de V13 se consultan únicamente como referencia de comparación sobre la selección admisible.

Esta versión estudia si se pueden detectar dos marcas del subtítulo desde puntos de cuerpo, manos y cara. Los puntajes son márgenes experimentales y el modelo no genera español. Una detección facial única no asegura que no haya más personas en el plano.

### Interfaz local

Instalar las dependencias de esta carpeta en Python 3.12. En Linux, desde la carpeta privada de V14, reemplazar la ruta de la primera línea por la del repositorio. Los archivos privados siguen fuera de Git.

```bash
export REPO=/ruta/a/repos_train
export PYTHONPATH="$REPO/tools"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$REPO/tools/slt_lsa_cli.py" v14 --screen una_toma.mp4
python "$REPO/tools/slt_lsa_cli.py" v14 r14 --pose "$(find work/x -name '*.npz' | sort | head -1)"
```

La primera orden revisa todos los cuadros, no usa pesos y siempre mantiene la abstención. Un resultado automático favorable deja pendiente la inspección visual. La segunda verifica el tensor en el manifiesto de tomas revisadas y aplica el modelo cuyo grupo de evaluación contiene ese clip. Para repetir la extracción desde un MP4 revisado, usar `v14 r14 --video ruta.mp4`. Un archivo desconocido devuelve abstención, incluso si tiene el mismo nombre que un original. La recaptura usa otro reloj y detector que la pose de origen y puede producir otro margen.

### Reproducción

El paquete privado conserva las poses compactas admitidas, las revisiones y los pesos. Estas órdenes comprueban las dos vías a partir de ese archivo, sin descargar los videos.

```bash
python -B -m slt_lsa.v14_train work r14 --check
python -B -m slt_lsa.v14_direction work v13 r14 --check
python -B -m slt_lsa.v14_local . local14 --check
python -B -m slt_lsa.v14_local_score . local14
python -B recount14/recount14.py --root . --out recount14/recount14.json
```

Para entrenar de nuevo en una carpeta vacía se necesitan además los dos catálogos originales, con las huellas fijadas en v14_data.py. No reemplazar el resultado sellado.

```bash
python -B -m slt_lsa.v14_data v13 lineage14/meta.csv ann.csv work replica
python -B -m slt_lsa.v14_train work replica
python -B -m slt_lsa.v14_score v13 replica ann.csv replica/informe.json
python -B -m slt_lsa.v14_direction work v13 replica
```

Para repetir [V14-L](../../research/SLT_V14_LOCAL.md) en otro directorio, ejecutar los dos comandos de localización con una ruta nueva en lugar de local14 y omitir --check. Usan el plan de tiempos congelado y la referencia r14 del paquete original. El barrido recorre todo el clip sin consultar cortes de subtítulo.

Los protocolos de [V14](../../research/SLT_V14_PROTOCOL.md) y [V14-D](../../research/SLT_V14_DIRECTION.md) fijan los límites de interpretación. Los controles en reversa, con cuadros mezclados y en blanco responden a preguntas diferentes. Una corrección de detección no valida una traducción ni habilita pruebas con personas.

## Ejecución local de versiones históricas

Usar Python 3.12 en un entorno aislado. Ejecutar desde la raíz del repositorio. Los comandos usan la carpeta privada `../experimento` con los archivos de la entrega descomprimidos. Mantener los pesos y datos fuera de Git.

```bash
python -m venv .venv
# Linux o macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
python -m pip install -r tools/slt_lsa/requirements.txt
python tools/slt_lsa_cli.py transfer ../experimento/weights
python tools/slt_lsa_cli.py camera ../experimento/runs/fusion ../experimento/weights --video muestra.mp4 --whole --experimental
python tools/slt_lsa_cli.py camera ../experimento/runs/fusion ../experimento/weights --camera 0 --experimental
```

La primera descarga obtiene los tres checkpoints originales de SHuBERT, alrededor de 1,28 GB. Se valida el SHA-256 antes de cargar con `weights_only=True`. Para PyTorch en CPU Linux se probó la rueda 2.7.1+cpu. Se puede instalar primero con `python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu`. No hace falta enviar videos a ninguna API. La captura local procesa una persona a la vez. Salir con Ctrl+C.

El modo de clip completo está pensado para un enunciado ya recortado. Sin `--whole`, el sistema vuelve a estimar los últimos 12 segundos cada 2 segundos y emite una línea JSON. Estos tiempos se cambian con `--seconds` y `--hop`. Las hipótesis de ventanas superpuestas pueden repetirse. No hay segmentación lingüística automática ni garantía de latencia. Al no indicar `--experimental`, el sistema informa calidad y mantiene el texto oculto. El filtro de visibilidad es técnico y no calibra la corrección semántica.

## Reproducción

Para entrenar con el tratamiento corregido del relleno, utilizar otro directorio nuevo y suficiente espacio para las descargas. El siguiente comando recupera medios públicos de la revisión fijada, entrena desde cero los tres adaptadores y genera controles y evaluaciones. El entrenamiento ignora los archivos del conjunto TEST. Para reproducir la parte de los diez MP4 se puede agregar `--water-videos RUTA` con los archivos originales y sus nombres de catálogo.

```bash
python tools/slt_lsa_cli.py replay ../repeticion --cohort-file ../experimento/t73_ids.json
python -m unittest discover -s tools -p 'test_*.py'
python -m unittest discover -s tests
```

Se puede sustituir `--cohort-file` por `--archives RUTA` si están disponibles las cuatro partes originales. Se puede inspeccionar cada etapa con `python tools/slt_lsa_cli.py` y el argumento `--help` del subcomando. La opción de piloto permite entrenar un subconjunto con otra finalidad, sin entrar a la evaluación fija. La ejecución en GPU con `--device cuda` requiere una versión compatible de PyTorch. La reproducción exacta puede variar según decodificador de video, sistema y hardware.

## Qué se entrenó

- Entrada de pose de GloSL con 543 puntos. A 16 Hz se conservan 17 puntos de torso y cabeza, 42 de manos y 42 faciales, con máscaras, desplazamientos entre observaciones válidas y postura de siete puntos. El video aporta recortes locales de cada mano y de la cara.
- Adaptación de SHuBERT con pesos congelados de dos ViT-S/14 DINOv2 y 12 capas temporales. Para la CPU se utilizan recortes RGB de 56 × 56 a 4 Hz, posiciones interpoladas y retención del último descriptor durante cuatro pasos. Se promedian los estados normalizados de las capas 6, 9 y 12. La resolución, el muestreo, las máscaras y la preparación difieren del sistema original. En los ejemplos sin RGB se anula esta rama. No se atribuye competencia en LSA al preentrenamiento en ASL.
- Fusión de postura, desplazamiento, visibilidad y representación transferida a 96 dimensiones. Convolución temporal y dos capas Transformer sobre la ventana completa, con un clasificador auxiliar de presencia de palabras. El decodificador autorregresivo de dos capas genera subpalabras en español sin lista de frases candidatas. Los subtítulos supervisan la secuencia entera. La máscara causal del texto no vuelve causal al codificador visual.
- El modo de cámara usa MediaPipe Holistic local. Puede diferir del estimador de GloSL. Las asociaciones de identidad y los movimientos finos de dedos son fuentes de error. El modelo no incorpora pesos internos de ChatGPT ni usa traducciones generadas por un asistente para etiquetar el corpus.

## Procedencia y límites

Los datos, pesos de terceros y código tienen condiciones de uso separadas. Los medios y checkpoints de terceros se recuperan de las fuentes, no se redistribuyen en GitHub. Las referencias del conjunto de noticias no constituyen una certificación de fidelidad lingüística.

- [LSA-T · MIDUSI](https://midusi.github.io/lsa-t/) y [revisión GloSL](https://huggingface.co/datasets/pedroodb/glosl-lsat/tree/2d50746aac2d6640a5d955e26264424b93401a28). Dal Bianco y colaboradores, IBERAMIA 2022.
- [SHuBERT · Gueuwou y colaboradores, ACL 2025](https://shubert.pals.ttic.edu/), [código de referencia](https://github.com/ShesterG/SHuBERT/tree/cc1929326075bfbad7ad73159b2acf84356059bb) y [pesos publicados por sus autores](https://drive.google.com/drive/folders/1aOZEkENp2B-5sRq5F67dYsirnHwsFjKV).

### Diagnósticos complementarios

Tras reproducir la ejecución y conservar los conjuntos separados, se pueden repetir los dos diagnósticos exploratorios. No actualizan pesos del traductor.

```bash
python tools/slt_lsa_cli.py probe ../repeticion/annotations.csv ../repeticion/store ../repeticion/independent ../repeticion/results/probe.json
python tools/slt_lsa_cli.py contrast ../repeticion/independent ../repeticion/weights ../repeticion/runs/fusion ../repeticion/results/fusion/test ../repeticion/results/contrast.json
```


### Historial de la corrida

El ajuste de los pesos entregados se realizó con el [código original](https://github.com/GatDeguin/repos_train/tree/eb084a829ff8f257bd7a135b65819ddfc99d1737). Tras identificar una dependencia del relleno, se repitieron las mediciones sin volver a ajustar los pesos. Los resultados publicados se calculan con la máscara corregida. Para reproducir la ejecución histórica, se debe entrenar con esa revisión y evaluar con la actual. El comando de repetición de la revisión actual aplica la corrección también en el entrenamiento.

## Segunda serie de traducción

[Resultados, controles y límites de la segunda serie](../../research/SLT_TRAJECTORY_RESULTS.md). La interfaz de cámara reconoce las dos generaciones de pesos. Para usar el paquete privado de contrastes, descomprimirlo en una carpeta hermana llamada `contrastes`. Los comandos siguientes suponen que se instalaron las dependencias anteriores. No se envían imágenes a servicios externos.

```bash
python tools/slt_lsa_cli.py transfer ../contrastes/weights
python tools/slt_lsa_cli.py camera ../contrastes/runs/trajectory_rank ../contrastes/weights --video muestra.mp4 --whole --experimental
python tools/slt_lsa_cli.py camera ../contrastes/runs/trajectory ../contrastes/weights --camera 0 --experimental
```

La salida experimental puede contener datos inventados. La ruta de cámara omite el texto salvo que se solicite explícitamente. Los nombres de modelo disponibles incluyen `trajectory`, `trajectory_pose` y `trajectory_rank`.

Para repetir la serie completa desde una carpeta nueva fuera de Git, ejecutar una vez cada comando. La primera etapa reconstruye los medios y los controles del estudio anterior. La segunda entrena los tres adaptadores y ejecuta la reserva, los emparejamientos, la repetición exploratoria y la prueba desde MP4. La última vuelve a cotejar las predicciones con los archivos de evaluación. La fusión que se entrena actualmente incluye la corrección de relleno descrita arriba y puede diferir de la fusión histórica del paquete.

```bash
python tools/slt_lsa_cli.py replay ../repeticion --cohort-file ../contrastes/t73_ids.json
python tools/slt_lsa_cli.py series ../repeticion
python tools/slt_lsa_cli.py series ../repeticion --audit-only
```

Con el caché de entrenamiento ya construido, `python tools/slt_lsa_cli.py trajectory ../repeticion/annotations.csv ../repeticion/store ../otra_corrida --arm trajectory_rank` permite reentrenar solo el adaptador de contraste. Los subcomandos `reserve`, `paircheck`, `recheck` y `pixels` permiten ejecutar cada prueba por separado. Los tres modelos nuevos recibieron únicamente matrices visuales en la generación. La evaluación de asignaciones con subtítulos se guarda por separado en `assignment.json`.

## Tercera serie con 2.474 secuencias

[Protocolo](../../research/SLT_SEMANTIC_PROTOCOL.md) y [resultados](../../research/SLT_SEMANTIC_RESULTS.md). Las versiones 1, 2 y 3 comparten la interfaz `Predictor`. Para inspeccionar la corrida principal, descomprimir el paquete privado en una carpeta hermana llamada `semantica`. Desde la raíz del repositorio, con Python 3.12 en un entorno aislado, ejecutar lo siguiente.

```bash
python -m pip install -r tools/slt_lsa/requirements.txt
python tools/slt_lsa_cli.py transfer ../semantica/weights
python tools/slt_lsa_cli.py camera ../semantica/runs/plus3 ../semantica/weights --video muestra.mp4 --whole --experimental
```

El texto de la cámara está desactivado por defecto. La inferencia no necesita el codificador de español. Para auditar las predicciones del paquete, recuperar la tabla de la revisión fijada y ejecutar el cotejo. La rutina valida las huellas, las asignaciones por clave, la ausencia de archivos repetidos y las métricas globales. No vuelve a entrenar.

```bash
python -c "import urllib.request as u; u.urlretrieve('https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/2d50746aac2d6640a5d955e26264424b93401a28/annotations.csv','../semantica/annotations.csv')"
python tools/slt_lsa_cli.py evidence ../semantica/annotations.csv ../semantica/runs ../semantica/round3 plus3 base3 initial3 trajectory_rank trajectory_pose --save ../semantica/revision.json
```

Para reconstruir la tercera serie desde una carpeta de trabajo nueva, primero reconstruir el caché original con `replay`. Si ya se hizo, omitir ese paso. Los siguientes comandos suponen Bash. Los medios, los pesos y las salidas deben quedar fuera del repositorio. Para reproducir la comparación histórica de dos modelos previos se utilizan sus adaptadores incluidos en el paquete privado.

```bash
python -m pip install -r tools/slt_lsa/semantic-requirements.txt
W=../repeticion
P=../semantica
python tools/slt_lsa_cli.py replay "$W" --cohort-file "$P/t73_ids.json"
C="$W/annotations.csv"
T="$W/runs/fusion/training.json"
E="$W/extended"
python tools/slt_lsa_cli.py expand "$C" "$T" "$E"
python tools/slt_lsa_cli.py enrich "$C" "$T" "$E" "$W/weights" --train-count 80
python tools/slt_lsa_cli.py language "$C" "$T" "$W/language" "$E/es.npz"
python tools/slt_lsa_cli.py grounded "$C" "$T" "$W/store" "$E" "$W/runs/initial3" --add 0
python tools/slt_lsa_cli.py grounded "$C" "$T" "$W/store" "$E" "$W/runs/base3" --without-teacher
python tools/slt_lsa_cli.py grounded "$C" "$T" "$W/store" "$E" "$W/runs/plus3"
python tools/slt_lsa_cli.py assessment "$C" "$T" "$E" --controls "$W/weights" --out "$W/round3" --models "$W/runs/plus3" "$W/runs/base3" "$W/runs/initial3" "$P/runs/trajectory_rank" "$P/runs/trajectory_pose"
python tools/slt_lsa_cli.py evidence "$C" "$W/runs" "$W/round3" plus3 base3 initial3 --language "$W/language" --save "$W/revision.json"
```

El último comando resume las tres variantes reentrenadas. Las referencias históricas están en las carpetas de evaluación respectivas. La opción `--language` añade las comparaciones por similitud con MiniLM. Las descargas de modelos se verifican con SHA-256 y la carga usa pesos locales de tipo safetensors. Esta serie hereda los límites de uso y las fuentes de LSA-T, GloSL y SHuBERT indicados anteriormente.

## Cuarta serie · Evidencia temporal

[Protocolo](../../research/SLT_LOCALIZATION_PROTOCOL.md), [réplica en desarrollo](../../research/SLT_LOCALIZATION_REPLICATION.md) y [resultados](../../research/SLT_LOCALIZATION_RESULTS.md). La interfaz de inferencia admite la versión 4. Ninguna variante está validada para interpretar conversaciones.

### Comprobación del paquete privado

Descomprimir `SLT-LSA-Tramos.zip` junto al repositorio para obtener `../tramos`. Con Python 3.12 y las dependencias de `requirements.txt`, los siguientes comandos permiten auditar los resultados sin descargar videos. Solo se necesita la tabla de anotaciones de la revisión fijada. Si ya está disponible, omitir la descarga y pasar su ruta al segundo comando.

```bash
python -c "import urllib.request as u; u.urlretrieve('https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/2d50746aac2d6640a5d955e26264424b93401a28/annotations.csv','../tramos/annotations.csv')"
python tools/slt_lsa_cli.py check_localization ../tramos/annotations.csv ../tramos --save ../tramos/revision.json
```

Se verifican pesos, claves, huellas de contenido, mapas, predicciones y métricas de los dos paneles. Se vuelven a calcular los criterios de sustitución desde el texto guardado y la especificidad desde los costos archivados. Volver a producir esos costos sí requiere las representaciones visuales. Para probar el traductor en un video acotado, descargar los codificadores compartidos una sola vez.

```bash
python tools/slt_lsa_cli.py transfer ../tramos/weights
python tools/slt_lsa_cli.py camera ../tramos/runs/timed4 ../tramos/weights --video muestra.mp4 --whole --experimental
```

La cámara admite `--camera 0` en lugar de `--video muestra.mp4 --whole`. El indicador `--experimental` permite inspeccionar hipótesis sin validar. Se usa una ventana móvil cuando no se especifica `--whole`.

### Reentrenamiento y pruebas con intervención

Ejecutar en Bash desde la raíz del repositorio. Preparar primero el caché de la tercera serie hasta entrenar `plus3`, inclusive. Se puede pasar `../tramos/t73_ids.json` a `replay` y omitir los modelos `initial3` y `base3`. Cada salida nueva de entrenamiento o generación necesita una ruta sin resultados anteriores. El verificador debe tener la misma lista de ajuste, los mismos archivos de origen y el mismo tokenizador.

```bash
W=../repeticion
C="$W/annotations.csv"
T="$W/runs/fusion/training.json"
S="$W/runs"
F="$W/panel4"
D="$W/panel4dev"
python tools/slt_lsa_cli.py temporal "$C" "$T" "$W/store" "$W/extended" "$S/plus3" "$S/timed4"
python tools/slt_lsa_cli.py temporal "$C" "$T" "$W/store" "$W/extended" "$S/plus3" "$S/plain4" --without-ctc
python tools/slt_lsa_cli.py temporal_panel "$C" "$T" "$F" "$W/weights"
python tools/slt_lsa_cli.py erase "$C" "$T" "$F" "$W/weights"
python tools/slt_lsa_cli.py localization "$C" "$T" "$F" "$S/plus3" "$W/round4" "$S/timed4" "$S/plain4"
python tools/slt_lsa_cli.py substitute "$C" "$T" "$F" "$W/weights" "$S/plus3" "$W/round4" "$S/timed4"
python tools/slt_lsa_cli.py temporal_panel "$C" "$T" "$D" "$W/weights" --replication
python tools/slt_lsa_cli.py erase "$C" "$T" "$D" "$W/weights" --replication
python tools/slt_lsa_cli.py localization "$C" "$T" "$D" "$S/plus3" "$W/round4dev" "$S/timed4" "$S/plain4" --replication
python tools/slt_lsa_cli.py check_localization "$C" "$W" --save "$W/revision4.json"
python tools/slt_lsa_cli.py pixels "$C" "$W/independent" "$W/weights" "$W/repixels" "$W/raw4" "$S/timed4" "$S/plain4" "$S/plus3"
```

La opción `--rescore` de `localization` verifica los archivos sellados y recalcula costos y diagnósticos desde el caché sin generar de nuevo. Las cuatro ventanas se intervienen antes del codificador temporal congelado. El control de mapa ajeno intercambia únicamente propuestas. El control de entrada ajena intercambia los clips completos. Las sustituciones parciales remuestrean puntos y características de recortes RGB del donante, con desplazamiento nulo en las uniones. Son estímulos artificiales para investigación.

## Quinta serie · Unidades visuales recurrentes

Consultar el [protocolo](../../research/SLT_UNITS_PROTOCOL.md), la [configuración de las comparaciones](../../research/SLT_UNITS_CONFIGURATION.md) y los [resultados de los siete modelos](../../research/SLT_UNITS_RESULTS.md). La versión 5 usa segmentos de duración física fija y prototipos de palabras con supervisión débil. Cada hipótesis se genera en español sin transcripción de entrada. El modelo tiene vocabulario cerrado y puede producir errores de sentido aun cuando el español resulte plausible. La salida de la cámara continúa desactivada por defecto.

### Usar los adaptadores y verificar la entrega

Descomprimir el paquete privado en una carpeta llamada `unidades` al lado del repositorio. Se necesita Python 3.12 y el entorno de `requirements.txt` descrito arriba. Para comprobar los experimentos conservados sin reconstruir los videos, usar la tabla de la revisión fijada. Omitir la descarga si ya se dispone del archivo.

```bash
python -c "import urllib.request as u; u.urlretrieve('https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/2d50746aac2d6640a5d955e26264424b93401a28/annotations.csv','../unidades/annotations.csv')"
python tools/slt_lsa_cli.py unit_audit ../unidades/annotations.csv ../unidades --check
```

El control revisa las huellas de modelos, textos libres y mapas. Comprueba la alineación por clave, la ampliación de TRAIN y la separación por grabación y por archivo. Recalcula métricas, asignaciones y diagnósticos a partir de las salidas guardadas. Para repetir la inferencia local sobre un MP4, recuperar primero los pesos visuales compartidos.

```bash
python tools/slt_lsa_cli.py transfer ../unidades/weights
python tools/slt_lsa_cli.py camera ../unidades/runs/units5 ../unidades/weights --video muestra.mp4 --whole --experimental --unit-cuts
python tools/slt_lsa_cli.py camera ../unidades/runs/units5 ../unidades/weights --camera 0 --seconds 12 --hop 2 --experimental --unit-peaks
```

Con `--unit-peaks` se informan el instante de mayor activación por término emitido y el primer y último cuadro de pose en la ventana alrededor del máximo. Las marcas usan el reloj observado y quedan referidas al comienzo de la captura. Con `--unit-cuts` también se vuelve a ejecutar el codificador temporal cuatro veces. El índice de intervalo va de 0 a 3. Se contrasta la pérdida del término al anular por separado tramos de igual longitud. Algunos cuadros pueden quedar fuera de los tramos. La activación completa puede depender de contexto más amplio por la rama transferida. No equivale a una anotación lingüística. Las opciones requieren el modelo con supervisión local y el indicador experimental. La ejecución en cámara utiliza ventanas móviles sin confirmar límites de frases.

### Reproducir el ajuste

Los comandos suponen Bash en la raíz del repositorio. Se reutiliza la preparación de la tercera serie hasta `plus3` inclusive, con la lista privada de la cohorte histórica. Si ya hay cachés verificados, no hace falta repetirlos. Se deben mantener fuera de Git los modelos y los archivos de datos. Los comandos siguientes suponen `../repeticion` como carpeta de trabajo y los modelos históricos `plus3`, `timed4` y `plain4` ya disponibles en `runs`. El paquete de la quinta serie también los contiene. No mezclar la lista de fuentes de un procesamiento con otro diferente.

```bash
W=../repeticion
C="$W/annotations.csv"
S="$W/runs"
T="$S/fusion/training.json"
R="$S/plus3/training.json"
M="$W/more5"
F="$W/test5"
D="$W/panel4dev"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python tools/slt_lsa_cli.py unit_data "$C" "$R" "$M"
python tools/slt_lsa_cli.py unit_panel "$C" "$T" "$F" "$W/weights"
python tools/slt_lsa_cli.py erase "$C" "$T" "$F" "$W/weights" --units
python tools/slt_lsa_cli.py temporal_panel "$C" "$T" "$D" "$W/weights" --replication
python tools/slt_lsa_cli.py erase "$C" "$T" "$D" "$W/weights" --replication
python tools/slt_lsa_cli.py unit_train "$C" "$T" "$R" "$W/store" "$W/extended" "$M" "$S/pilot5" --count 0
python tools/slt_lsa_cli.py unit_train "$C" "$T" "$R" "$W/store" "$W/extended" "$M" "$S/pilotglobal5" --count 0 --global-only
python tools/slt_lsa_cli.py unit_train "$C" "$T" "$R" "$W/store" "$W/extended" "$M" "$S/units5" --staged
python tools/slt_lsa_cli.py unit_train "$C" "$T" "$R" "$W/store" "$W/extended" "$M" "$S/global5" --staged --global-only
models=("$S/units5" "$S/global5" "$S/pilot5" "$S/pilotglobal5" "$S/plus3" "$S/timed4" "$S/plain4")
python tools/slt_lsa_cli.py unit_assessment "$C" "$T" "$D" "$W/round5dev" "${models[@]}" --dev
python tools/slt_lsa_cli.py unit_assessment "$C" "$T" "$F" "$W/round5" "${models[@]}"
python tools/slt_lsa_cli.py unit_audit "$C" "$W" --language "$W/language"
python tools/slt_lsa_cli.py unit_audit "$C" "$W" --check
python tools/slt_lsa_cli.py unit_ablation "$W"
python tools/slt_lsa_cli.py pixels "$C" "$W/independent" "$W/weights" "$W/repixels" "$W/raw5" "$S/units5" "$S/global5"
```

El análisis exploratorio `unit_ablation` vuelve a calcular el F1 con cada modalidad y la salida del clip vecino. Escribe `ablation.json` a partir de las predicciones guardadas. También puede ejecutarse sobre la entrega descomprimida con `python tools/slt_lsa_cli.py unit_ablation ../unidades`.

La opción `--language` necesita las dependencias de `semantic-requirements.txt` y comprueba la descarga de MiniLM. Es un diagnóstico posterior a la generación. Para omitirlo en otra ejecución, usar `unit_audit` sin esa opción en un directorio nuevo. El control basado solo en duración usa frecuencias de TRAIN ponderadas por una gaussiana sobre el logaritmo de la duración, con ancho 0,30.

El modo `--staged` guarda un punto de continuación al completar cada época y lo elimina al finalizar correctamente. Para retomar una ejecución interrumpida con el mismo conjunto y las mismas opciones, añadir `--resume`. Se validan la semilla, la configuración, los textos, el tokenizador y el manifiesto acumulado. La opción `--wait` permite esperar hasta la cantidad indicada de segundos por cada archivo aún en preparación. La secuencia de etapas es independiente del orden de descarga. Se puede usar `unit_assessment --rescore` para volver a puntuar predicciones selladas y `--check` para comprobar que coinciden con las métricas guardadas.

## SLT-LSA V6

El [informe de las dos comparaciones](../../research/SLT_V6_RESULTS.md) detalla los resultados en LSA-T, con [protocolo principal](../../research/SLT_V6_PROTOCOL.md) y [ajuste adicional de signos](../../research/SLT_V6_PUNCTUATION.md). El modo de investigación incluye tres variantes con tres semillas cada una. La variante C usa los 729 puntos de GNM Prediction GLR v4 EDGE_XXS y su incertidumbre. No se detectó una ventaja estable en traducción continua.

### Verificar los pesos y las métricas guardadas

Los comandos siguientes se ejecutan en Bash desde la raíz del repositorio, con Python 3.12. Extraer la carpeta privada `v6` junto al repositorio. Para instalación CPU se puede instalar primero PyTorch 2.7.1 desde el índice CPU correspondiente. Los modelos se probaron en Linux.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r tools/slt_lsa/requirements.txt -r tools/slt_lsa/gnm-requirements.txt
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
W=../v6
P="$W/prior"
C="$W/annotations.csv"
cli() { python tools/slt_lsa_cli.py "$@"; }
(cd "$W" && sha256sum -c SHA256SUMS.txt)
python -c "import urllib.request as u; u.urlretrieve('https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/2d50746aac2d6640a5d955e26264424b93401a28/annotations.csv','$C')"
cli v6_score "$C" "$P" "$W/run6" --pixels --check
cli v6_score "$C" "$P" "$W/marks" --pixels --check
```

Los dos comandos comprueban los modelos, la separación de grabaciones y las salidas guardadas, incluidas las intervenciones y el control por duración. Para reconstruir las salidas a partir de los videos se requiere descargar los extractores externos y los clips.

### Video o cámara

```bash
cli transfer "$W/weights"
PYTHONPATH=tools python -c "from pathlib import Path; from slt_lsa.v6_gnm import install; install(Path('$W/glr'))"
cli camera "$W/run6/C61201" "$W/weights" --glr "$W/glr" --video muestra.mp4 --whole --experimental
cli camera "$W/marks/C61201" "$W/weights" --glr "$W/glr" --video muestra.mp4 --whole --experimental
cli camera "$W/run6/B61201" "$W/weights" --video muestra.mp4 --whole --experimental
cli camera "$W/run6/C61201" "$W/weights" --glr "$W/glr" --camera 0 --seconds 12 --hop 2 --experimental
```

Se muestra la primera semilla por orden, sin elegirla por sus resultados. Cambiar 61201 por 61202 o 61203 para repetir con las demás. Los directorios `run6` y `marks` distinguen el protocolo principal del exploratorio. El campo `prob_neg_question` contiene dos salidas auxiliares en orden de negación e interrogación. No son probabilidades calibradas de traducción correcta. El campo `glr_coverage` indica en cuántos instantes hubo recorte. Se omite el texto sin `--experimental` o si la captura no supera los controles de seguimiento. La latencia informada como `compute_ms` excluye la captura y el rastreo. El procesamiento de cámara no tiene garantía de tiempo real.

### Reproducir el ajuste completo

Se necesita el paquete privado como fuente de los pesos de V5 y el manifiesto. Usar directorios nuevos para evitar mezclar resultados. Los comandos descargan 560 MP4 y sus poses. Se mantienen fuera del repositorio. La versión fijada del modelo y las huellas de los extractores se validan antes de usarlos.

```bash
D="$W/data"
R="$W/reproduction"
M="$W/reproduction-marks"
cli v6_data "$C" "$P" "$D" --fetch --jobs 8
cli v6_gnm "$C" "$D" "$W/glr" --jobs 6
cli v6_base "$C" "$D" "$W/weights"
cli v6_train "$C" "$P" "$D" "$R"
cli v6_predict "$C" "$P" "$D" "$R"
cli v6_pixels "$C" "$P" "$D" "$W/weights" "$W/glr" "$R"
cli v6_score "$C" "$P" "$R" --pixels
cli v6_replay "$C" "$P" "$D" "$R" --pixels
cli v6_marks "$C" "$P" "$D" "$R" "$M"
cli v6_predict "$C" "$P" "$D" "$M"
cli v6_pixels "$C" "$P" "$D" "$W/weights" "$W/glr" "$M"
cli v6_score "$C" "$P" "$M" --pixels
cli v6_replay "$C" "$P" "$D" "$M" --pixels
```

El comando `v6_pixels` vuelve a rastrear sin poses del catálogo y reutiliza esa extracción en la segunda comparación. El comando `v6_replay` valida los archivos fuente y repite la generación con características verificadas y lotes invertidos. Para auditar archivos de caché se debe conservar el mismo directorio de extracción. Si se reconstruyen en otro equipo, los hashes de contenedores y cálculos en coma flotante pueden variar. El protocolo no supone identidad binaria entre plataformas.

## SLT-LSA V7

El [protocolo](../../research/SLT_V7_PROTOCOL.md) y el [informe](../../research/SLT_V7_RESULTS.md) describen el estudio con 15 adaptadores y 6 referencias. V7 conserva el modelo V6-B con puntuación ajustada como base congelada. El entrenamiento de N, Q y D estudia la negación, la interrogación y la dependencia visual. T reúne los tres objetivos. El control 0 recibe el mismo presupuesto y sólo la pérdida de traducción. Los cinco usan los mismos tamaños y un módulo temporal de 108.585 parámetros. Las salidas están restringidas al modo experimental.

### Verificación de la entrega privada

Extraer la carpeta v7 al lado del repositorio. En Bash desde la raíz del repositorio, usar Python 3.12 y el entorno del proyecto. El archivo v7-requirements.txt incorpora el analizador de español para obtener etiquetas débiles y evaluar las hipótesis. La inferencia por cámara funciona sin el analizador.

```bash
python -m pip install -r tools/slt_lsa/requirements.txt -r tools/slt_lsa/v7-requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=../v7
C="$W/annotations.csv"
P="$W/prior"
B="$W/run6"
M="$W/marks"
R="$W/run7"
D="$W/data"
X="$W/extra"
slt_lsa_v7() { python tools/slt_lsa_cli.py "$@"; }
(cd "$W" && sha256sum -c SHA256SUMS.txt)
python -c "import urllib.request as u; u.urlretrieve('https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/2d50746aac2d6640a5d955e26264424b93401a28/annotations.csv','$C')"
slt_lsa_v7 v7_score "$C" "$P" "$B" "$M" "$R" --check
PYTHONPATH=tools python "$W/verificacion/coverage7.py" "$C" "$R"
(cd "$W" && python verificacion/audit7.py --prior prior/units5 --check-v7 > recuento.json)
```

El auditor independiente usa la biblioteca estándar de Python. Comprueba 945 series, sin el análisis sintáctico de spaCy. Las siglas B y P corresponden a V6-B original y V6-B con el ajuste posterior de signos. Las carpetas que comienzan con cero son el control V7-0. Las métricas por entrada y semilla se guardan en run7/summary.json. El diagnóstico sobre los 360 clips de ajuste se guarda aparte en run7/fit.json.

### Inferencia por MP4 y cámara

```bash
slt_lsa_v7 transfer "$W/weights"
slt_lsa_v7 camera "$R/T61201" "$W/weights" --video muestra.mp4 --whole --experimental
slt_lsa_v7 camera "$R/T61201" "$W/weights" --camera 0 --seconds 12 --hop 2
```

El segundo ejemplo de inferencia mantiene la abstención. Sólo agregar --experimental para inspeccionar hipótesis sin validar. Se usa la primera semilla por orden. V7 trabaja con las trayectorias direccionales de V6-B. La cámara no utiliza GNM. Las ventanas se recalculan y no ofrecen garantía de traducción en tiempo real.

### Repetir el entrenamiento y los controles

Se requieren los MP4, las poses y los extractores externos. La entrega contiene los pesos iniciales de V6-B. Para repetir desde los medios, conservar la extracción original de V6 o reconstruirla con los siguientes comandos. El manifiesto de 360 ejemplos incluye las huellas del canal GNM de V6 aunque esté inactivo en B. La reconstrucción de los cachés y la inferencia pueden variar por plataforma. Los comandos de verificación anteriores no requieren reconstruirlos.

```bash
python -m pip install -r tools/slt_lsa/gnm-requirements.txt
slt_lsa_v7 transfer "$W/weights"
slt_lsa_v7 v6_data "$C" "$P" "$D" --fetch --jobs 8
slt_lsa_v7 v6_gnm "$C" "$D" "$W/glr" --jobs 6
slt_lsa_v7 v6_base "$C" "$D" "$W/weights"
slt_lsa_v7 v6_pixels "$C" "$P" "$D" "$W/weights" "$W/glr" "$B" --prepare-only
slt_lsa_v7 v7_panel "$C" "$P" "$X" --fetch --jobs 8
slt_lsa_v7 v6_base "$C" "$X" "$W/weights"
NEW="$W/repeticion7"
slt_lsa_v7 v7_train "$C" "$P" "$D" "$M" "$NEW" --threads 1
slt_lsa_v7 v7_predict "$C" "$P" "$D" "$X" "$B" "$M" "$NEW"
slt_lsa_v7 v7_predict "$C" "$P" "$D" "$X" "$B" "$M" "$NEW" --replay
slt_lsa_v7 v7_score "$C" "$P" "$B" "$M" "$NEW"
slt_lsa_v7 v7_diagnostic "$C" "$P" "$D" "$B" "$M" "$NEW"
(cd "$W" && python verificacion/motion7.py > movimiento.json)
(cd "$W" && python verificacion/copies7.py --jobs 3 > barrido.json)
```

La primera ejecución genera los cinco modos. El intercambio simple permuta las traducciones de videos completos. La versión remuestreada interpola las representaciones visuales del otro video hasta la longitud del original. La inversión cambia el orden de los intervalos de 250 ms ya codificados. No reconstruye los fotogramas dentro de cada intervalo ni recalcula el codificador congelado en sentido inverso. La repetición modifica el orden y el tamaño de lote de las entradas reales. La auditoría visual busca segmentos de movimiento similares entre archivos aunque no coincida su huella.

## SLT-LSA V8

El [protocolo](../../research/SLT_V8_PROTOCOL.md) y el [informe de resultados](../../research/SLT_V8_RESULTS.md) explican la separación entre clasificación con referencias conocidas y traducción libre. V8 permanece en investigación. La validación fue exclusivamente automática.

### Verificar la entrega

La carpeta privada descomprimida es `v8`. Contiene los tres modelos completos V, los controles Z y las referencias históricas B, P y T. Para verificar los resultados se necesita el CSV publicado de la revisión de LSA-T indicada abajo. No hacen falta los MP4 ni los extractores para este recuento. Ejecutar con Python 3.12 desde la raíz de este repositorio. Ajustar W a la ruta correspondiente.

```bash
W="$(cd ../v8 && pwd)"
C="$W/annotations.csv"
P="$W/prior"
B="$W/run6"
M="$W/marks"
R="$W/run7"
D="$W/data"
X="$W/extra"
U="$W/unseen8"
O="$W/run8"
slt_lsa_v8() { python tools/slt_lsa_cli.py "$@"; }
(cd "$W" && sha256sum -c SHA256SUMS.txt)
python -m pip install -r tools/slt_lsa/requirements.txt -r tools/slt_lsa/v7-requirements.txt
python -c "import urllib.request as u; u.urlretrieve('https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/2d50746aac2d6640a5d955e26264424b93401a28/annotations.csv','$C')"
slt_lsa_v8 v8_score "$C" "$P" "$B" "$M" "$R" "$O" --check
(cd "$W" && python verificacion/audit8.py --prior prior/units5 > recuento.json)
```

La primera evaluación verifica también pesos congelados, paneles, controles y análisis de dependencias del español. El segundo auditor usa la biblioteca estándar y recalcula las métricas léxicas y de marcas de B, P, T y V, incluidas las comparaciones por emisión. El informe original de ese auditor incluye comprobación de medios. Para repetirla con los archivos originales se agrega `--media`.

### Inferencia experimental

```bash
slt_lsa_v8 transfer "$W/weights"
slt_lsa_v8 camera "$O/V61201" "$W/weights" --video muestra.mp4 --whole --experimental
slt_lsa_v8 camera "$O/V61201" "$W/weights" --camera 0 --seconds 12 --hop 2
```

La primera semilla se usa por orden. Sin `--experimental` se mantiene la abstención. La ruta de cámara se ensayó con un MP4 local. La extracción de píxeles usa MediaPipe y las redes de visión externas. V8 no activa el canal GLR. La inferencia por clip no necesita el CSV, spaCy, candidatos de texto ni etiquetas.

### Reentrenar con los datos de origen

Los medios y los pesos de terceros están fuera del paquete. Sólo para reproducir desde los archivos originales, instalar las dependencias adicionales y generar las cachés. El registro multimodal histórico incluye huellas de GNM. Se requiere conservar o reproducir esa parte de V6 para repetir los paneles históricos exactamente, aunque la rama GLR esté desactivada en los modelos comparados. Las extracciones se comprueban por huella y pueden variar entre plataformas. Trabajar en rutas nuevas para evitar sobrescribir evidencias. Los tamaños de lote e hilos de entrenamiento se fijan en el código.

```bash
python -m pip install -r tools/slt_lsa/gnm-requirements.txt
slt_lsa_v8 transfer "$W/weights"
slt_lsa_v8 v6_data "$C" "$P" "$D" --fetch --jobs 8
slt_lsa_v8 v6_gnm "$C" "$D" "$W/glr" --jobs 6
slt_lsa_v8 v6_base "$C" "$D" "$W/weights"
slt_lsa_v8 v6_pixels "$C" "$P" "$D" "$W/weights" "$W/glr" "$B" --prepare-only
slt_lsa_v8 v7_panel "$C" "$P" "$X" --fetch --jobs 8
slt_lsa_v8 v6_base "$C" "$X" "$W/weights"
slt_lsa_v8 v8_reserve "$C" "$P" "$U" --fetch
slt_lsa_v8 v6_base "$C" "$U" "$W/weights"
slt_lsa_v8 v8_reserve "$C" "$P" "$U" --verify
A="$W/pose8"
K="$W/cache8"
N="$W/repeticion8"
slt_lsa_v8 v8_data "$C" "$P/units5/training.json" "$A" --poses "$D/pose"
slt_lsa_v8 v8_labels "$C" "$P" "$K"
slt_lsa_v8 v8_cache "$C" "$P" "$A" "$D" "$M" "$K" "$N"
slt_lsa_v8 v8_ssl "$C" "$P" "$A" "$K" "$N"
slt_lsa_v8 v8_teacher "$M" "$K"
slt_lsa_v8 v8_train "$K" "$M" "$N" --prepare
slt_lsa_v8 v8_train "$K" "$M" "$N"
```

### Predicciones, controles y diagnósticos

Para ejecutar esta parte con el modelo entregado y las cachés originales, definir N igual a O. Para una repetición desde cero, conservar la ruta N de la etapa anterior. Las predicciones originales se verifican antes de aceptar una repetición. El siguiente bloque usa arreglos de Bash.

```bash
args8=("$C" "$D" "$X" "$U" "$B" "$M" "$R" "$N")
slt_lsa_v8 v8_predict "${args8[@]}"
slt_lsa_v8 v8_predict "${args8[@]}" --replay
slt_lsa_v8 v8_score "$C" "$P" "$B" "$M" "$R" "$N"
slt_lsa_v8 v8_probe "${args8[@]}"
slt_lsa_v8 v8_assignment "${args8[@]}" "$P"
slt_lsa_v8 v8_controls "${args8[@]}" "$P"
slt_lsa_v8 v8_localization "${args8[@]}" "$P"
slt_lsa_v8 v8_fit "${args8[@]}" "$P"
```

La inferencia libre termina antes de la prueba con los dos subtítulos conocidos. El diagnóstico de ajuste usa sólo los 360 clips RGB de entrenamiento. La última época se conserva para todos los modelos. La prueba de localización mide la sensibilidad interna al ocultar un intervalo, sin marcas temporales de señas individuales.

## SLT-LSA V9

El [protocolo](../../research/SLT_V9_PROTOCOL.md) y el [informe](../../research/SLT_V9_RESULTS.md) distinguen ajuste, generalización y controles posteriores. Las hipótesis experimentales pueden inventar nombres, cantidades, negaciones y preguntas. La ruta habitual se abstiene de emitir subtítulos. No se habilitó una evaluación humana.

### Verificar resultados sin descargar los videos

Usar Python 3.12 y Bash desde la raíz del repositorio. W apunta al directorio privado v9 descomprimido. También se puede trabajar desde su carpeta codigo, definiendo W como la ruta absoluta de la carpeta superior. El CSV fuente se obtiene de la revisión fijada. Los comandos de puntuación verifican la tabla, los pesos y las huellas de entradas y predicciones. La verificación física de las señales requiere los medios.

```bash
W="$(cd ../v9 && pwd)"
C="$W/annotations.csv"
B="$W/v8"
O="$W/run9"
export PYTHONPATH="$PWD/tools"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
slt_lsa_v9() { python tools/slt_lsa_cli.py "$@"; }
(cd "$W" && sha256sum -c SHA256SUMS.txt)
python -m pip install -r tools/slt_lsa/requirements.txt -r tools/slt_lsa/v7-requirements.txt
REV=2d50746aac2d6640a5d955e26264424b93401a28
curl -fL "https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/$REV/annotations.csv" -o "$C"
slt_lsa_v9 v9_score "$C" "$B" "$W/data" "$O" --check
slt_lsa_v9 v9_open_score "$C" "$B" "$W/data" "$O" --check
(cd "$W" && python verificacion/audit9.py > recuento.json && cmp recuento.json verificacion/audit9.json)
```

El archivo de resultados reúne métricas por panel, modelo, condición y semilla. Las filas de B, P y T son medias históricas. El auditor independiente usa Python estándar y cubre las 888 series de V8 y K, L, C. Para repetir el censo textual, ejecutar `python "$W/verificacion/pares9.py" "$C"` con las dependencias lingüísticas. Para comprobar la cobertura original usar `slt_lsa_v9 v9_coverage "$C" "$B" "$W/cobertura_nueva"`.

### Usar un MP4 local en modo experimental

Se toma la primera semilla según el orden fijado. El modo de diagnóstico suprime la hipótesis. El siguiente bloque también muestra cómo activar la salida experimental con un archivo. Los extractores se obtienen por separado.

```bash
slt_lsa_v9 transfer "$W/weights"
slt_lsa_v9 camera "$O/C61201" "$W/weights" --video muestra.mp4 --whole
slt_lsa_v9 camera "$O/C61201" "$W/weights" --video muestra.mp4 --whole --experimental
```

### Preparar señales y entrenar desde V8

Se requieren las tres bases V8 del paquete. Usar rutas nuevas para las salidas y mantener la evidencia original intacta. Las cachés se verifican por hash. Diferencias de plataforma, ruedas numéricas y decodificación pueden impedir la reproducción exacta. Las descargas de medios, su procesamiento y los pesos externos requieren varios GB adicionales. El archivo de metadatos aporta las huellas LFS de MP4 y poses.

```bash
D="$W/data"
S="$W/stress9"
M="$W/meta9.json"
N="$W/repeticion9"
curl -fL "https://huggingface.co/api/datasets/pedroodb/glosl-lsat/revision/$REV?blobs=true" -o "$M"
slt_lsa_v9 v9_fetch "$C" "$B" "$D" --metadata "$M" --jobs 8
slt_lsa_v9 v6_base "$C" "$D" "$W/weights"
slt_lsa_v9 v9_reserve "$C" "$B" "$D" --metadata "$M" --fetch --weights "$W/weights"
slt_lsa_v9 v9_stress "$C" "$B" "$D" "$W/weights" "$M" "$S"
for seed in 61201 61202 61203
do
    slt_lsa_v9 v9_train "$C" "$B" "$D" "$N" --seed "$seed"
    slt_lsa_v9 v9_predict "$C" "$B" "$D" "$S" "$N" --seed "$seed"
    slt_lsa_v9 v9_predict "$C" "$B" "$D" "$S" "$N" --seed "$seed" --replay
done
slt_lsa_v9 v9_score "$C" "$B" "$D" "$N"
```

### Diagnósticos adicionales

Para evaluar directamente los modelos entregados, definir N igual a O tras preparar los medios. Omitir el entrenamiento de D sin la bandera de reproducción si ya existe el modelo. La variante D se entrenó después del protocolo inicial. El ensayo con subtítulos invertidos guarda resultados y descarta sus pesos temporales. El control de recuperación en pantalla partida se limita a los videos en que falló la verificación inicial de manos.

```bash
slt_lsa_v9 v9_swap "$C" "$B" "$D" "$N"
for seed in 61201 61202 61203
do
    slt_lsa_v9 v9_flip "$C" "$B" "$D" "$N" --seed "$seed"
    if [ ! -d "$N/open/D$seed" ]; then
        slt_lsa_v9 v9_open "$C" "$B" "$D" "$S" "$N/open" --seed "$seed"
    fi
    slt_lsa_v9 v9_open "$C" "$B" "$D" "$S" "$N/open" --seed "$seed" --replay
done
slt_lsa_v9 v9_open_score "$C" "$B" "$D" "$N"
slt_lsa_v9 v9_pixels "$B" "$D" "$W/weights" "$N" --panel focus
slt_lsa_v9 v9_pixels "$B" "$D" "$W/weights" "$N" --panel prospect
slt_lsa_v9 v9_recover "$B" "$D" "$W/weights" "$N"
```

Los scripts privados de sensibilidad y exportación usan rutas relativas a W y las predicciones entregadas en run9. Con las cachés ya preparadas se puede repetir el análisis desde W con `python verificacion/quality9.py`. Luego `python verificacion/export9.py` produce la tabla desde las métricas principales, de fragmentos y de sensibilidad. La reproducción de los resultados de captura usa MP4 locales. No se necesita convocar participantes.

## SLT-LSA V10

Ciclo acotado para aprender asociaciones visuales de los subtítulos de LSA-T. El [protocolo de selección](../../research/SLT_V10_PROTOCOL.md) fija los cambios admitidos. El [informe](../../research/SLT_V10_RESULTS.md) distingue la traducción libre de los diagnósticos con palabras de referencia. La [prueba de localización](../../research/SLT_V10_LOCALIZE.md) controla el efecto de anular una ventana frente a otra de actividad similar.

### Verificar un ciclo cerrado

Usar Python 3.12 en la raíz del repositorio y definir W como ruta absoluta de la carpeta extraída del paquete privado. Las referencias externas se recuperan de la revisión fijada en el catálogo. Conservar los resultados originales sin cambios. El recuento independiente usa sólo Python y NumPy. La evaluación de estructura en español requiere también el modelo de spaCy.

```bash
export PYTHONPATH="$PWD/tools"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
slt_lsa_v10() { python tools/slt_lsa_cli.py "$@"; }
C="$W/annotations.csv"
B="$W/v8"
H="$W/run9"
O="$W/r10"
D="$W/data"
T="$W/pose10"
M="$W/meta9.json"
REV=2d50746aac2d6640a5d955e26264424b93401a28
(cd "$W" && sha256sum -c SHA256SUMS.txt)
python -m pip install -r tools/slt_lsa/requirements.txt -r tools/slt_lsa/v7-requirements.txt
curl -fL "https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/$REV/annotations.csv" -o "$C"
slt_lsa_v10 v10_recount --self-test
slt_lsa_v10 v10_recount --csv "$C" --run9 "$H" --r10 "$O" > "$W/recuento.json"
slt_lsa_v10 v10_score "$C" "$H" "$O" --check
slt_lsa_v10 v10_diagnose "$C" "$H" "$D" "$O" --check
slt_lsa_v10 v10_rsi "$C" "$H" "$O" --check
slt_lsa_v10 v10_repair "$C" "$W/dry10/trial.json" "$O/language" "$O/repair" --check
```

El primer recuento compara claves, sellos, contrastes léxicos, indicadores, F1 de contenido, WER y coincidencias exactas. La verificación del ciclo compara esas medidas automáticamente y recalcula la regla de decisión a partir del resumen. El módulo de diagnóstico usa también etiquetas tomadas de la referencia después del cierre. Nunca se pasan al traductor de cámara ni al selector.

### Probar un MP4 sin publicar subtítulos

El modelo principal acepta 505 componentes geométricos por muestra. La interfaz conserva el segundo argumento por compatibilidad. En V10 no descarga pesos externos para inferencia. La opción de salida experimental se limita a depuración. Cada clip completo utiliza también fotogramas futuros.

```bash
slt_lsa_v10 camera "$O" unused --video muestra.mp4 --whole
slt_lsa_v10 camera "$O" unused --video muestra.mp4 --whole --experimental
```

### Reentrenar a partir del catálogo

Reservar almacenamiento para los medios de V9, las poses de TRAIN y los extractores. La descarga de las poses se reanuda por archivo. Los manifiestos y resultados antiguos están en la entrega. Las cachés de video, detectores externos y el catálogo se obtienen aparte. Los cambios en versiones, plataformas o aritmética pueden producir diferencias de hash. Una discrepancia invalida la reproducción exacta y debe investigarse antes de comparar.

```bash
curl -fL "https://huggingface.co/api/datasets/pedroodb/glosl-lsat/revision/$REV?blobs=true" -o "$M"
slt_lsa_v10 transfer "$W/weights"
slt_lsa_v10 v9_fetch "$C" "$B" "$D" --metadata "$M" --jobs 8
slt_lsa_v10 v6_base "$C" "$D" "$W/weights"
slt_lsa_v10 v9_reserve "$C" "$B" "$D" --metadata "$M" --fetch --weights "$W/weights"
slt_lsa_v10 v10_reserve "$C" "$B" "$D" "$W/reserva10" --metadata "$M" --fetch --weights "$W/weights"
slt_lsa_v10 v8_data "$C" "$B/prior/units5/training.json" "$T" --poses "$D/pose" --jobs 8
slt_lsa_v10 v10_rsi "$C" "$H" "$W/repeticion10" --run --v8 "$B" --data "$D" --poses "$T" --metadata "$M" --pilot "$W/piloto10"
```

La opción `--run` exige directorios nuevos para la réplica y su piloto. Ejecuta en orden los cuatro niveles de búsqueda, las réplicas y el control de etiquetas, el generador, la ruta directa, el especialista, el piloto, la reparación, la predicción sellada, la reproducción, la evaluación y los diagnósticos. El experimento de investigación original realizó algunas de estas tareas en paralelo. La réplica usa todos los bloques descargados antes de comenzar. Las decisiones dependen del desarrollo histórico y de los umbrales fijados. Ningún resultado externo realimenta los pesos.

Si se interrumpe el detector se puede reanudar con `slt_lsa_v10 v10_loop "$C" "$B" "$H" "$D" "$T" "$W/repeticion10"`. Para repetir inferencia con los pesos entregados y las cachés reconstruidas, usar `slt_lsa_v10 v10_predict "$C" "$B" "$H" "$D" "$T" "$O" --replay`. Para repetir las oclusiones, usar `slt_lsa_v10 v10_localize "$C" "$B" "$H" "$D" "$T" "$O"`. Los archivos sellados no se sustituyen si cambian. Una nueva hipótesis requiere otro ciclo que conserve el historial de pruebas ya consultadas.

### Comprobaciones posteriores

[V10.1](../../research/SLT_V10_WITHIN.md) predice una vez cada clip de TRAIN con cuatro modelos ajustados sin su emisión. [V10.2](../../research/SLT_V10_BRIDGE.md) prueba los cuatro modelos lineales ajustados sobre todo TRAIN con el español de V10 congelado. Son experimentos separados del selector. Los resultados entregados de V10.2 se pueden puntuar de nuevo sin reconstruir los videos con el primer comando. Para los dos restantes se necesitan las cachés y directorios de salida nuevos.

```bash
slt_lsa_v10 v10_bridge "$C" "$B/prior/units5/training.json" "$T" "$H" "$D" "$O" "$W/bridge10" --check
slt_lsa_v10 v10_within "$C" "$B/prior/units5/training.json" "$T" "$O/concepts.json" "$W/replica_within10"
slt_lsa_v10 v10_bridge "$C" "$B/prior/units5/training.json" "$T" "$H" "$D" "$O" "$W/replica_bridge10"
```

El diagnóstico `slt_lsa_v10 v10_capacity "$C" "$H" "$O" "$W/capacity10.json" --check` utiliza exclusivamente 360 referencias de TRAIN. Compara conservar palabras por función gramatical o al azar con el mismo número por clip. La puntuación y el orden provienen de la referencia. El mismo analizador interviene al seleccionar y al puntuar, lo que puede favorecer esa selección. Es una prueba de pérdida de información en español.

## SLT-LSA V11

Ver el [informe y las limitaciones](../../research/SLT_V11_RESULTS.md) y los protocolos de [realización](../../research/SLT_V11_PROTOCOL.md), [percepción](../../research/SLT_V11_VISION.md) y [dinámica facial](../../research/SLT_V11_FACE.md). El modelo devuelto por la cámara es V11. La variante de enlaces aprendidos se conserva como diagnóstico. No se habilitaron subtítulos públicos ni validación con personas.

Desde la raíz del repositorio, con Python 3.12, usar la ruta absoluta de la carpeta privada descomprimida para W. Para el recuento semántico se requiere el analizador español de V7. Para probar la cámara bastan los pesos privados de V11 y el entorno de inferencia. El segundo argumento de cámara se conserva por compatibilidad y se ignora en esta versión.

```bash
python -m pip install -r tools/slt_lsa/requirements.txt -r tools/slt_lsa/v7-requirements.txt
export PYTHONPATH="$PWD/tools" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W="$(cd ../SLT-LSA-V11 && pwd)"
C="$W/annotations.csv"
B="$W/v8/prior/units5/training.json"
REV=2d50746aac2d6640a5d955e26264424b93401a28
test -f "$C" || curl -fL "https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/$REV/annotations.csv" -o "$C"
python tools/slt_lsa_cli.py v11_rsi "$C" "$B" "$W/run9" "$W/r10" "$W/r11" --check
python tools/slt_lsa_cli.py v11_face "$C" "$B" "$W/face11" --check
python tools/slt_lsa_cli.py camera "$W/r11" unused --video muestra.mp4 --whole
python tools/slt_lsa_cli.py camera "$W/r11" unused --video muestra.mp4 --whole --experimental
```

La comprobación sin archivos de video reproduce las seis redes de español en emisiones apartadas, recalcula medidas de ambos recorridos, verifica los pesos visuales y regenera el texto de todas las condiciones desde los eventos sellados. Para volver a ejecutar el detector visual con los 493 medios verificados agregar `--data "$D"` al comando de verificación. Para entrenar de cero usar las cachés de V10, incluida la reserva adicional, y las 6.744 poses de TRAIN con manifiesto de cierre. D y T indican esas dos rutas. Los directorios de resultados nuevos deben estar libres.

```bash
python tools/slt_lsa_cli.py v11_rsi "$C" "$B" "$W/run9" "$W/r10" "$W/repeticion11" --run --poses "$T" --data "$D"
python tools/slt_lsa_cli.py v11_face "$C" "$B" "$W/repeticion11-face" --poses "$T"
```

El ciclo ejecuta extracción de eventos de TRAIN, seis ajustes, repetición con lotes invertidos, decisión interna, aprendizaje visual, predicción, controles y decisión. La opción `--close` verifica una corrida ya puntuada y registra su cierre. Los resultados no se reemplazan si difieren. El ensayo inicial ejecutó algunos ajustes en paralelo. La comparación de detectores usa datos históricos. La validación por emisión de V11.1 es un diagnóstico separado de la decisión principal.

Los scripts [links11.py](../../research/v11/links11.py) y [transfer11.py](../../research/v11/transfer11.py) se ejecutan desde W, con PYTHONPATH apuntando al directorio tools. Usar `python links11.py --check` y `python transfer11.py --check` sobre los archivos privados. La primera comprobación usa sólo TRAIN. La segunda cambia los enlaces de eventos visuales ya congelados, sin reentrenar. Para repetirlos desde cero usar una copia nueva con los mismos insumos, la carpeta links11 con sólo PROTOCOL.md y sin la carpeta transfer11. Mantener todos los datos, registros por clip y pesos fuera del repositorio.

## SLT-LSA V12

Leer los [resultados y limitaciones de V12.1](../../research/SLT_V12_RESULTS.md) antes de interpretar los eventos. Para los comandos siguientes, partir de la raíz del repositorio con Python 3.12, las dependencias anteriores de V11 y una copia privada de SLT-LSA-V12 en el directorio superior. Para la verificación integral se necesita annotations.csv de la revisión GloSL indicada en el proyecto. El paquete contiene el subconjunto necesario de los registros de V11. No agregarlo a Git.

```bash
export REPO="$PWD"
export PYTHONPATH="$REPO/tools"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd ../SLT-LSA-V12
python -B check12.py --files-only
python -B check12.py --jobs 2
```

La API V12-A necesita sólo el directorio transfer y las dependencias de inferencia. El primer comando lee un archivo entero y el segundo mantiene una ventana finita. Ambos requieren aceptación explícita del modo experimental. Si la cobertura es insuficiente se devuelve una lista vacía. El campo text es nulo con cualquier entrada y release es falso. No se establece precisión semántica ni latencia de cámara.

```bash
python "$REPO/tools/slt_lsa_cli.py" v12 r12/transfer --video video.mp4 --whole --experimental
python "$REPO/tools/slt_lsa_cli.py" v12 r12/transfer --camera 0 --seconds 12 --hop 2 --experimental
```

Para recalcular en una carpeta privada desde los insumos archivados, usar destinos vacíos. Los cinco pliegues originales se sellan antes de puntuar. La auditoría V12.1 verifica la huella de la partición y recalcula tablas y pesos con las emisiones agrupadas.

```bash
for kind in main agreement
do
  dest="nuevo-$kind"
  bash run12.sh "$kind" "$dest"
  python -m slt_lsa.v12_score annotations.csv SLT-LSA-V11 "$dest" --kind "$kind"
done
python -m slt_lsa.v12_train annotations.csv SLT-LSA-V11 nuevo-main --capture capture12
bash compose12.sh main nuevo-d
python components12.py --check
for j in 0 1 2 3 4
do
  python -m slt_lsa.v12_components annotations.csv SLT-LSA-V11 nuevo-121 --fold "$j"
done
python -m slt_lsa.v12_components annotations.csv SLT-LSA-V11 nuevo-121 --seal
python -m slt_lsa.v12_components annotations.csv SLT-LSA-V11 nuevo-121 --score
```

B requiere las poses restauradas y verificadas de acuerdo con pose12/RECAPTURE.md. Para la ampliación hay que comprobar el informe de visibilidad y el de calidad antes de recalcular las características. Los controles de B modifican la secuencia antes de codificar.

```bash
bash run12.sh local nuevo-b
python -m slt_lsa.v12_score annotations.csv SLT-LSA-V11 nuevo-b --kind local
python -m slt_lsa.v12_features annotations.csv SLT-LSA-V11 nuevo-full --kind full
bash run12.sh full nuevo-full
python -m slt_lsa.v12_score annotations.csv SLT-LSA-V11 nuevo-full --kind full
```

Los archivos de V12.1 incluyen los resultados por emisión. En la comparación principal se remuestrean los componentes completos. Las claves de sensibilidad al excluir un grupo corresponden a la huella SHA-256 del primer identificador de emisión ya seudonimizado de ese grupo. Los datos de otras versiones y los pesos no se publican.

## SLT-LSA V13

Consultar el [protocolo](../../research/SLT_V13_PROTOCOL.md) y los [resultados](../../research/SLT_V13_RESULTS.md). Esta versión devuelve indicadores visuales de presencia de negación o pregunta con supervisión débil. El puntaje de una ventana depende de los bloques vecinos y la dinámica reciente. Los cortes se aplican al clip. No interpretar los puntajes como probabilidades ni como una alineación lingüística. No hay salida pública de texto.

Desde la raíz del repositorio en Linux con las dependencias del proyecto para Python 3.12, y la carpeta privada descomprimida a la misma altura que el repositorio, se puede verificar la entrega sin obtener el catálogo. El control con catálogo reconstruye además las etiquetas, la selección de pares, el visor y el recuento independiente.

```bash
export REPO="$PWD"
export PYTHONPATH="$REPO/tools"
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd ../SLT-LSA-V13
python -B check13.py --files-only
python -B check13.py --no-csv --jobs 2
REV=2d50746aac2d6640a5d955e26264424b93401a28
test -f annotations.csv || curl -fL "https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/$REV/annotations.csv" -o annotations.csv
python -B check13.py --jobs 2
```

### Diagnóstico local

Elegir la entrada según el material disponible. El modo de cámara utiliza la ventana recibida hasta el momento. El modo de dos pistas necesita un archivo con personas en lados fijos. Cada mitad se sigue con un estado independiente y en toda su altura. Nunca se mezclan las puntuaciones de personas distintas. El sistema no identifica quién está expresando cada cláusula.

```bash
python "$REPO/tools/slt_lsa_cli.py" v13 r13 --experimental --video video.mp4 --whole
python "$REPO/tools/slt_lsa_cli.py" v13 r13 --experimental --video dos_personas.mp4 --whole --two-tracks
python "$REPO/tools/slt_lsa_cli.py" v13 r13 --experimental --camera 0 --seconds 12 --hop 2
```

Una pista necesita al menos 12 muestras, cobertura media de manos del 12,5 % y de cara del 50 %, con percentil 90 de separación temporal inferior a 0,2 s. Si no se cumplen esas condiciones se omiten los puntajes. El campo text permanece nulo y release permanece en falso. Estos controles de disponibilidad no garantizan que la cámara siga a la persona correcta. La puntuación de investigación incluye todos los clips con referencia conocida para no favorecer a un modelo que omita casos difíciles.

### Reentrenamiento

Para conservar la evidencia original, usar una carpeta de salida nueva. La restauración completa requiere descargar las poses del proveedor. La verificación se detiene si una huella no coincide. Conservar el protocolo sin cambios y los finales de línea de los archivos originales. Las cinco matrices temporales ocupan unos 5,3 GiB. Usar CPU y un proceso por vez para minimizar la memoria.

```bash
python -B pose12/restore_6744.py --fetch
python -B -m slt_lsa.v13_data annotations.csv . nuevo13
for mode in real static shuffle reverse blank
do
  python -B -m slt_lsa.v13_extract . pose12 nuevo13 --mode "$mode"
done
for j in 0 1 2 3 4
do
  python -B -m slt_lsa.v13_train nuevo13 --fold "$j"
done
python -B -m slt_lsa.v13_infer . nuevo13
python -B -m slt_lsa.v13_replay nuevo13
python -B -m slt_lsa.v13_score . nuevo13
python -B recount13.py --root nuevo13 --out recuento-nuevo13.json
```

Las predicciones se guardan antes de puntuar. Cada carpeta fold contiene las dos redes principales, el control permutado, sus huellas, los umbrales, las salidas y las trazas individuales. La aplicación local sólo carga las dos redes principales por pliegue. Para validar se usaron predicciones de un solo pliegue por clip de TRAIN. No usar las diez redes reunidas para medir desempeño sobre el mismo TRAIN. Instrucciones de captura adicional y de verificación por caso en el material privado.
