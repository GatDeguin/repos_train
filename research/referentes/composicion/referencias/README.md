# Reconocedores congelados sobre «dos horas» y «tres horas»

Las dos animaciones de UNCuyo se decodificaron directamente con Pillow. Cada fotograma conservó su duración editorial de 10 o 20 ms. En *dos horas* se presentaron 352 cuadros RGB distintos en 5,88 s y en *tres horas*, 256 en 4,26 s. Para cada tasa de trabajo se tomó el primer fotograma original disponible a partir de cada instante de la rejilla. No hubo transcodificación ni interpolación.

| Método y valor de referencia | Mano observable | Elección 2 frente a 3 | Elección entre 1 y 10 |
|---|---:|---|---|
| SIGNALIS, 2 | 2/71 | Abstención | Abstención |
| SIGNALIS, 3 | 5/52 | Abstención | Abstención |
| SLI, 2 | 0/88 | Abstención | Abstención |
| SLI, 3 | 13/64 | 3 | 1; el 3 quedó segundo |

SIGNALIS empleó sus modelos originales de mano y pose y su seguidor con umbral 0,60 y persistencia original. La primera emisión confirmada determina el ranking; en su ausencia se cuenta abstención. El clasificador nativo tiene once clases, de 0 a 10. Las lecturas cerradas restringen su ranking confirmado a 1–10 y a 2/3. En esta prueba se abstuvo siempre, tanto con los clips originales como con vacío, máscara sin geometría, estático, desordenado, inverso y las coordenadas del otro clip.

SLI empleó las mismas diez plantillas de numerales de Sueñaletras, el mismo peso congelado y la configuración con 100 % de representación latente seleccionada en la prueba léxica anterior. La elección restringida a dos alternativas usa el mismo ranking de las diez. El original y el desordenado alcanzaron 1/2 en binaria y 0/2 entre diez. La inversión dio 1/2 en ambas, el donante dio 0/2 en ambas y estático, máscara y vacío se abstuvieron en las dos. Estos dos ejemplos no sirven para estimar precisión de población ni adquisición de número gramatical. El registro de manos describe la observabilidad de cada extractor.

## Repetición
Asignar GIF a la carpeta que contiene las dos animaciones ya descargadas, ASSETS a los cuatro archivos fijados de SLI mediante ../../encoder/acquire.py, MODELOS a los originales de SIGNALIS que adquiere research/numerales/referencias_numericas/acquire_signal.py, y PLANTILLAS a la carpeta de las diez poses SF1 en features/numerales/A que reconstruye la receta de ../../encoder/README.md. El directorio privado mantiene el material intermedio y sólo se publican mediciones.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$ASSETS:../../encoder:$PYTHONPATH"
python extraer_gif.py "$GIF" "$PRIV/horas" "$MODELOS" "$PRIV/recepciones.json"
python sli.py "$ASSETS/sli-sentences-phone-v1.onnx" "$PLANTILLAS" "$PRIV/horas" "$PRIV/SLI.json"
node signalis.mjs "$PRIV/horas" "$MODELOS/MateoRo2003-motor.js" "$MODELOS/MateoRo2003-numeros.json" "$PRIV/SIGNALIS.json"
```

Se usaron MediaPipe 0.10.21, numpy 1.26.4, OpenCV 4.10.0, ONNX 1.20.0 y ONNX Runtime 1.23.2. Las duraciones por cuadro se verificaron desde la estructura GIF. [Tiempos, cuadros y manos observadas](recepciones.json) · [Controles SLI](SLI.json) · [Controles SIGNALIS](SIGNALIS.json)
