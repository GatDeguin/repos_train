# V10 · Control secundario de localización temporal

El objetivo es medir si el apoyo local de una réplica predice qué zona afecta a las otras dos. Este control exploratorio se añadió con V10 en marcha y no modifica la selección ni la decisión de uso. No usa referencias para elegir la forma, la zona o la comparación.

1. La semilla 61201 elige la forma de mayor logit corregido entre las 361 posiciones léxicas. Se excluyen las dos etiquetas de negación y pregunta. Los empates se resuelven por orden del vocabulario y luego por tiempo inicial. La forma puede tener probabilidad baja y puede no estar en la traducción.
2. Si el máximo local de esa forma está en el intervalo j, se toman 12 muestras comenzando en 4j − 4, ajustando el inicio a los límites del clip. Son 750 ms en la grilla nominal de 16 Hz. El contexto de la red abarca hasta 21 muestras, por lo que el recorte de evidencia no equivale a un límite de seña.
3. Se busca en el mismo clip otra ventana disjunta de igual longitud y fase módulo cuatro. La actividad es la media del cambio absoluto de las posiciones normalizadas entre pasos consecutivos dentro de la ventana. Los puntos ausentes en cualquiera de los dos instantes aportan cero. La razón de actividades debe quedar entre 2/3 y 1,5 y la disponibilidad de puntos de las manos no debe diferir más de 25 puntos porcentuales. Se minimiza la suma del valor absoluto del logaritmo de la razón y de la diferencia absoluta de disponibilidad. En un empate se elige el inicio más temprano. Se contabilizan los clips demasiado cortos, sin movimiento en la zona elegida o sin control comparable.
4. Se anulan las 12 observaciones y máscaras de cada ventana por separado y se recalculan los movimientos. Las semillas 61202 y 61203 miden la caída del logit del clip para la forma elegida. Una ventaja positiva significa que borrar la zona propuesta lo redujo más que borrar el control. La especificidad resta a esa ventaja la media de las cuatro formas siguientes elegidas por 61201. También se calcula una comparación con todas las demás formas. Cada clip cuenta una vez al promediar las dos semillas, que comparten entrenamiento.
5. Después de verificar los sellos de V10 se guardan las intervenciones en localization.json antes de leer los subtítulos de referencia. localization_summary.json separa las coincidencias con la forma literal de las demás predicciones. La prevalencia esperada al permutar dentro de una emisión incluye la identidad y conserva las frecuencias marginales. Se informa la concentración por forma y la cobertura de los controles.

La anulación crea huecos artificiales. El máximo puede reflejar actividad, identidad o contexto compartido por las réplicas. Una coincidencia con el subtítulo no aporta un intervalo anotado por especialistas. El resultado sólo describe sensibilidad de los detectores y no prueba causalidad lingüística, reconocimiento de señas ni traducción.

Se ejecuta desde la carpeta del experimento con el directorio tools del proyecto en PYTHONPATH. El programa requiere los paneles sellados, los detectores originales y la caché de geometría de video. Las rutas de V8 y poses conservan la misma interfaz de la predicción principal.

```bash
python -m slt_lsa.v10_localize annotations.csv v8 run9 data pose10 r10
python -m unittest slt_lsa.test_v10_localize
```
