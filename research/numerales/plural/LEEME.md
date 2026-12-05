# Número gramatical en cuatro pasajes de LSA

Moretti, Sapei y Ferreyra (2023) examinaron la marcación del plural con señantes de LSA. Los ejemplos 4 y 5 identifican personas sordas en plural, el 10 variantes del coronavirus y el 16 empresas. El estudio proporciona glosa y traducción para cada pasaje. Las imágenes aparecen en las páginas 13, 16 y 19. [Artículo](https://doi.org/10.5281/zenodo.7956672) · [PDF utilizado](https://revele.uncoma.edu.ar/index.php/lingustica/es/article/download/4724/63268) · [Catálogo](https://github.com/GatDeguin/repos_train)

## Resultados

Las cuatro secuencias se recuperaron con el cliente del catálogo y se procesaron con la réplica congelada de T116. El puntaje compara la descripción del referente en plural y su alternativa en singular. Un sistema que siempre elija plural acertaría los cuatro. El metadato original detectó 2, 3, 0 y 2 personas en los clips. La pose importada aporta una trayectoria por clip. La identidad del señante activo requiere comprobación independiente. Los ejemplos 4 y 5 comparten el referente léxico. Los cuatro pertenecen a una emisión de TRAIN. La réplica no recibió esa emisión en su ajuste, pero la validación histórica de T116 sí incluía 16 clips de la emisión. Los cuatro identificadores examinados son diferentes de los empleados en ambas selecciones.

La réplica prefirió singular en 4/4 tanto con la señal correcta como en estático, desordenado, invertido, vacío y máscara. Con otra ventana de la misma emisión eligió plural en 1/4. Las cuatro preferencias originales persistieron al desplazar las fronteras 250 ms hacia cada lado, ampliarlas, recortarlas y tomar el clip completo. El determinante en español influye en la prueba. Al quitarlo, singular y plural de variante y empresa producen exactamente la misma representación. Para persona sorda el singular carece de factores activos. Estos resultados sólo describen la preferencia de la réplica en estas cuatro comparaciones. El diseño carece de singular atestiguado en el mismo conjunto de cuatro y no mide la proporción general de plurales reconocidos.

Cada foto se registró en el RGB del catálogo y se buscó su fotograma más parecido entre todos los del clip. Los anclajes estimados son 179, 198, 64 y 226. Dos están dentro del intervalo citado y dos quedan 0,10 y 0,17 s después del final redondeado. La mediana del error de gris en cada clip superó el error del fotograma elegido. El artículo atribuye el referente al pasaje, sin marcar de manera exhaustiva cada fotograma ni el intervalo de la seña de plural.

El portal institucional antiguo de los pares léxicos respondió HTTP 503. El anexo vigente remite a siete pares en YouTube. El manifiesto conserva los enlaces y los rótulos publicados. El singular y el plural de bicicleta se reservaron para una eventual evaluación visual y no se abrieron para puntuar. Fuera de esta emisión, los ejemplos 12 y 13 recogen un contraste de intérprete singular (02:13–02:16) y plural (03:08–03:15) en el mismo video titulado Empoderamiento en LSA - Mujeres Sordas Empoderadas. El portal de la revista indica CC BY-NC-SA 4.0 y Zenodo etiqueta el depósito de su PDF como CC BY 4.0. Los videos de terceros tienen condiciones propias. Los archivos de entrega contienen únicamente código, manifestaciones de los resultados, rótulos breves e identificadores.

## Cambio del objetivo de entrenamiento

Se implementó un codificador reversible de texto escrito con 259 símbolos, que preserva las diferencias de sufijo, orden y puntuación. Se verificaron 7/7 pares léxicos frente a 1/7 en T116 y 45/45 contrastes numéricos en cada grafía (letras y dígitos) frente a 0/45. Estas son propiedades de la representación objetivo. Un modelo entrenado todavía debe aprender a producir esos cambios a partir de la LSA. El prototipo conserva la distinción ortográfica entre dos y 2. La normalización elimina diferencias de caso y multiplicidad de espacios y respeta tildes significativas.

## Reproducción

Se necesitan los módulos de investigación T116, su cliente del catálogo con docs/catalog, el checkpoint privado de la réplica, el CSV fijado del catálogo y los metadatos oficiales de LSA-T. Las huellas constan en diagnostic.json. PY designa un intérprete con NumPy y pose-format y PYCV uno con OpenCV. pdftotext y pdfimages pertenecen a Poppler. Los programas admiten rutas como argumentos.

    python source_manifest.py /ruta/privada/articulo.pdf
    OPENBLAS_NUM_THREADS=1 "$PY" ground_plural.py "$RAIZ_T116" "$ANOTACIONES" "$META" "$PESOS" diagnostic.json
    python rgb_access.py "$ANOTACIONES" "$RAIZ_T116/tools"
    "$PYCV" visual_anchor.py /ruta/privada/articulo.pdf diagnostic.json . anchors.json
    "$PY" membership.py "$RUTA_REPLAY_T116" "$ANOTACIONES" diagnostic.json membership.json
    "$PY" audita_objetivo.py "$RAIZ_T116" "$PESOS" objetivo_resultados.json

rgb_access.py escribe temporalmente las cuatro fuentes en el directorio del programa. Las huellas RGB se conservan en anchors.json. Para las ventanas se aplicó el delta previo y posterior del editor con máximo de 0,5 s. El desfase entre duración obtenida y prevista fue inferior a 0,15 s en todos los casos. cn_rows.json y protocol.json fijaron las ventanas y el reparto de los sustantivos antes de la primera puntuación. El margen compara las dos cadenas declaradas, sin actualizar pesos. La auditoría de sensibilidad a los artículos y las cinco modificaciones de fronteras son diagnósticos posteriores, sin nueva selección de modelo.

Una comprobación adicional localizó en la base editorial de Sueñaletras Argentina los registros 323 y 324, nene y nenes. El directorio del ZIP confirma que hay un AVI por registro. Ambos quedaron reservados. El programa fuente_nene_reservada.py lee las tablas editoriales y el directorio del ZIP sin abrir ni descomprimir ninguno de los dos videos.

## Comprobación del señante y corrección del recorte

Comparé el lugar que ocupa la persona que se ve señando en los cuatro fotogramas registrados con la posición horizontal de la nariz en la pose importada. Hubo acuerdo en los ejemplos 5, 10 y 16. En el ejemplo 4 la persona de la derecha realizaba la emisión y el seguimiento estaba a la izquierda. Este resultado sólo identifica el lado en los cuatro instantes comprobados. El código conserva el dictamen espacial y la fuente, sin guardar una identificación personal.

Reextraje las dos mitades del RGB del ejemplo 4 con el mismo MediaPipe Holistic 0.10.21 en los 150 fotogramas originales. Con la señante correcta hubo mano visible en 150/150 y las dos manos en 130/150. El margen entre descripción plural y singular siguió negativo con cada fuente de geometría. La pista importada dio −2,068, la extracción izquierda −2,004 y la extracción derecha −2,105. El caso permite separar el error comprobado al seguir a la persona del error del comparador que persiste al corregirlo. Seleccioné la región después de ver las imágenes del artículo. Esta intervención es un diagnóstico retrospectivo, sin independencia para una nueva decisión de promoción.

    "$PY" audit_seguimiento.py "$RAIZ_T116/tools" "$ANOTACIONES" diagnostic.json anchors.json seguimiento.json
    "$PYCV" corrige_seguimiento.py "$RAIZ_T116" "$PESOS" diagnostic.json anchors.json cn_3.mp4 correccion.json

La segunda orden requiere MediaPipe 0.10.21, OpenCV, NumPy y las dependencias del modelo en el mismo intérprete. Ambas lecturas usan el mismo checkpoint.
