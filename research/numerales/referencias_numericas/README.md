# Referencia numérica SIGNALIS para SLT-LSA

El reconocedor original mantuvo sus once clases (0–10), su umbral 0,60 y su sostén de 0,5 s. Con una toma de HandUp por valor del 1 al 10, acertó 6/10 en la primera emisión y se abstuvo en 2/10. En 14 señas léxicas que designaban otros conceptos, emitió un número en 4/14 y mostró uno al terminar en 3/14. El control de imagen estática también acertó 6/10. La referencia queda limitada a reconocimiento aislado. [Código original de SIGNALIS](https://github.com/MateoRo2003/LDS/tree/e6a783e19db35205046c67c9b48411b31a2c7b4b)

`resultado.json` reúne Top-1/3/5, macro-F1, abstenciones y tiempos. Los tres primeros indicadores cuentan toda la muestra, incluidas las abstenciones. Las puntuaciones Top-3/5 usan el vector de probabilidades al recibir la primera emisión aceptada. `strict_one_correct_distinct` exige que todas las emisiones del clip nombren el valor correcto y que haya al menos una. `medicion.json` documenta entorno, recursos y alcance de la repetición.

## Reproducción

Desde la carpeta que contiene `referencias_numericas` y `procedencia`, usar un entorno experimental independiente con Python 3.12, Node 24 y OpenCV con soporte FFmpeg. El entorno medido usó MediaPipe 0.10.21, OpenCV 4.10.0 y NumPy 1.26.4. El directorio de trabajo guarda el corpus, geometrías y eventos individuales para el análisis local. En Linux o macOS se puede ejecutar el siguiente bloque. En Windows, el ejecutable del entorno creado con `py -3.12 -m venv entorno-signal` se encuentra en `entorno-signal\Scripts\python.exe`.

```sh
python3.12 -m venv entorno-signal
entorno-signal/bin/python -m pip install 'numpy==1.26.4' 'opencv-contrib-python==4.10.0.84' 'mediapipe==0.10.21'
entorno-signal/bin/python referencias_numericas/reproducir.py trabajo-privado
```

El programa verifica SHA-256 al adquirir los dos modelos de detección, el motor, los pesos y los medios. Admite `--archive copia_local.zip` para usar una copia verificada de los 281.292.228 bytes de Sueñaletras Argentina, `--models carpeta` para reutilizar modelos verificados y `--node ruta` para elegir el ejecutable de Node. Las rutas son argumentos locales. La descarga oficial de Sueñaletras contiene también otras actividades. Para los números se selecciona exclusivamente cada miembro `sign.avi` del 1 al 10. La reproducción completa adquiere además las 36 parejas léxicas ya abiertas y procesa con SIGNALIS las 14 monovista de desarrollo. [Sueñaletras Argentina](https://www.cedeti.cl/recursos-gratuitos/tecnologias-inclusivas/suenaletras/) · [HandUp](https://github.com/Avril2304/HandUp/tree/f6baaae16df94e8a58b0efeef378de09ac221ce3)

Para adquirir únicamente las diez tomas numéricas de cada colección, ejecutar `python referencias_numericas/adquirir.py trabajo-privado`. El comando completo genera `trabajo-privado/resumen.json` y `trabajo-privado/process_seconds.json`. Los segundos incluyen los costes del equipo usado y pueden variar. La latencia aquí medida corresponde a clips grabados y al procesamiento de sus fotogramas a un máximo de 12 Hz.
