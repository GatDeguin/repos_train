# El singular y el plural de «mes» en LSA

Se recuperaron dos entradas monovista de HandUp, procedentes del señario de LSA. El catálogo rotula MES (sign_522, campo de fuente «LSA Database») y MESES (sign_523, «señario_v2»). Ambos videos exhiben la marca Señario. Estos campos no certifican independencia de grabación ni de identidad entre las dos entradas. Sus huellas figuran en fuentes.json. Se consultaron los dos archivos completos, separados de los usados para entrenar las sondas. Una entrada de diccionario proporciona supervisión para el clip entero. Se desconoce la identidad comparativa de los señantes.

En Moretti, Sapei y Ferreyra (2023), figuras 1 a 4 y 9 a 12, hay fotografías de una persona produciendo singular y plural. En Boria y Muñoz Pérez (2020), tabla de la página 1, hay fotografías de otras realizaciones. En las celdas con dos fotogramas se empleó el último, tanto para singular como para plural. Una instantánea ilustrada puede tener flechas y mostrar sólo una fase de la seña. Los modelos recibieron articulaciones medidas con MediaPipe; nunca se usaron como atributos el texto del artículo, sus flechas, el número de fotos ni el tamaño original. Las marcas dibujadas aún pueden alterar el detector. Las fuentes publican diferencias de análisis acerca de la forma de expresar la pluralidad. [Moretti y colaboradores](https://doi.org/10.5281/zenodo.7956672) · [Boria y Muñoz Pérez](https://escuela-linguistica-de-buenos-aires.github.io/files/2020-workshop-BoriaMunozPerez.pdf) · [Revisión de HandUp](https://github.com/Avril2304/HandUp/commit/f6baaae16df94e8a58b0efeef378de09ac221ce3)

## Dos videos de otra fuente

El margen es la evidencia a favor del plural frente al singular. Los clasificadores posturales entrenados con fotos dieron ambos rótulos como singulares. Con 3 sustantivos distintos al de desarrollo acertaron 1/2; las dos fotos de MES como plantillas también dieron 1/2. Las manos aparecieron en 47 y 48 de los 48 instantes de validación, respectivamente. La inversión y la permutación conservan necesariamente el resultado de este modelo, porque toma la mediana de distancias posturales. El vacío y la máscara sin coordenadas produjeron abstención completa. resultado.json conserva los controles y los tiempos.

Las sondas anteriores, ajustadas sobre 37 pares de subtítulos de LSA-T, se reconstruyeron con hashes de pesos idénticos a los del informe anterior. Movimiento ordenó la pareja en el sentido esperado, aunque asignó singular a los dos clips; la permutación también logró ese orden. Postura y duración/visibilidad invirtieron el orden. El objetivo de T116 colapsa las alternativas «mes» y «meses» al mismo vector, generando empate en ambos casos. Ambos decodificadores T52 forzados eligieron «meses» en las dos entradas (1/2 cada uno) y ambos omitieron las dos formas en generación libre. El control estático también ordenó los dos clips correctamente para los T52. Clasificación léxica cerrada, con una toma por rótulo, no demuestra producción de frases ni permite medir sensibilidad en cámara.

## Desarrollo con imágenes y otros sustantivos

El ajuste utilizó cuatro pares de fotos, «persona», «mes», «libro» y «médico». Se evaluaron tres pares de las publicaciones con sustantivos excluidos del ajuste, dos realizaciones de «niño» y una de «moneda». Se acertaron 3/6 etiquetas y se ordenaron 2/3 pares; en ninguno se asignaron ambas etiquetas correctas a la vez. El control de mera visibilidad dio 2/6 y ordenó 0/3. De 16 orientaciones posibles al permutar las etiquetas de entrenamiento por par, ocho igualaron o superaron los 2/3 en orden. Esto no demuestra generalización de la pluralidad. Las fotos son diagnósticas y no reemplazan el movimiento. 

## Disponibilidad de evidencia de los autores

Zenodo incluye únicamente el PDF de Moretti. Sus imágenes individuales útiles se cotejaron contra la versión actual de la revista. El servicio de video antiguo de la UNCo respondió HTTP 503 y la versión actual lleva a YouTube. En el repositorio UNCo, el ítem 6fb2a96d-60e1-4733-b9e4-7364efff2d67 (uncomaid/18187) sirvió por API pública un único bundle LICENSE y license.txt. La versión del trabajo de Boria en el taller de Buenos Aires incluye la tabla y carece de enlaces a grabaciones o adjuntos. El par audiovisual de «mes» sí se decodificó. Para el diccionario UNCuyo se confirmó por el índice la pareja «Niño/a»/«Niños»; esas dos entradas no se puntuaron como video sin acceso al medio. «Aro/s», «media/s», «segundo/s» y «viejo/s» tienen ambigüedades que impiden usarlos como pares contrastivos únicamente desde los títulos. «CARTA» y «CARTAS» de HandUp designan correspondencia y naipes. Se preservaron las reservas históricas de bicicleta y del par nene/nenes CEDETi.

## Reproducción

Las fuentes compartidas aquí contienen código, hashes y mediciones agregadas. Obtener en privado (1) el PDF de la revista o su versión de Zenodo y (2) el PDF del taller de Buenos Aires referidos arriba. Se usó PyMuPDF para extraer por ID únicamente los objetos experimentales. Python 3.12, OpenCV 4.10, MediaPipe 0.10.21, NumPy y SciPy. Para reproducir los modelos históricos debe recrearse el entorno numérico del ajuste original a fin de satisfacer los hashes exactos de los pesos. Una segunda descarga de los dos videos produjo las mismas huellas. Al repetir la extracción y la clasificación se reprodujeron todos los resultados y las cuentas por clip; variaron sólo el tiempo y la memoria. Para las fotos de desarrollo, usar la copia del artículo de Zenodo o la de la revista dio resultados y huellas idénticos.

```bash
python fuentes.py "$PRIVADO" "$PRIVADO/fuentes.json" --moretti "$PDF_MORETTI" --boria "$PDF_BORIA"
python prueba.py "$PRIVADO" "$PRIVADO/resultado.json"
python fotos_dev.py "$PDF_MORETTI" "$PDF_BORIA" "$PRIVADO/fotos_dev.json"
```

Los componentes históricos nombrados en PYTHONPATH proceden de la ronda numérica anterior: `baselines/code`, `concordancia`, los archivos de ejecución T52 (visual, obra_pose, run, tokenizer, net_numpy), el adaptador external_scoring de T116 y los módulos originales T105–T116 junto al cliente del catálogo. Los archivos privados de pesos y el manifiesto de ajuste de concordancia pueden reconstruirse con las instrucciones previas, en research/numerales/REPRODUCIR.md. Los dos componentes finales se ejecutaron en procesos distintos para reproducir el entorno numérico histórico. [Receta de concordancia y pesos](https://github.com/GatDeguin/repos_train/blob/2bc657cb68257e1bbffeaa232c9e02c3cbf2d968/research/numerales/REPRODUCIR.md)

```bash
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$NUMERALES/baselines/code:$NUMERALES/concordancia:$T52_RUNTIME:$FIDELIDAD/lectura:$T116_PROJECT/research:$T116_PROJECT/tools"
"$PY_MEDIAPIPE" extraer_meses.py "$PRIVADO"
"$PY_T116" comparadores.py "$PRIVADO" "$T52_WEIGHTS" "$T116_CHECKPOINT" "$MANIFIESTO" "$CACHE_CONCORDANCIA" "$NUMERALES/concordancia/resultado.json" "$PRIVADO/comparadores.json"
```
