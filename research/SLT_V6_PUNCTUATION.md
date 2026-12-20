# V6 · Ajuste adicional de los dos signos

La comparación principal permanece congelada. Al revisar desarrollo se observó que ninguna de las nueve corridas emitía interrogación. En los primeros diagnósticos de ajuste, con prefijo conocido, ninguno de los dos símbolos nuevos alcanzó el primer lugar. Para separar este fallo del valor de GNM se agrega un análisis exploratorio común a A, B y C. La decisión se toma después de observar desarrollo y antes de consultar los resultados de prueba. Las predicciones de la primera comparación ya están guardadas.

## Intervención fijada

Se conservan los nueve modelos, todos los datos y los controles. Para cada modelo se vuelven a ajustar únicamente las filas de los dos símbolos de interrogación en las proyecciones de salida y contexto, incluidas las constantes. Se usan los 360 clips de ajuste con sus prefijos de entrenamiento. Las puntuaciones de las palabras existentes se mantienen fijas. El ajuste equivale a minimizar la entropía cruzada sobre los dos símbolos y la masa total de las demás palabras con regularización cuadrática de los incrementos de los pesos. Se fija L-BFGS en CPU con hasta 100 iteraciones, coeficiente de penalización 0,001 y sin ponderar clases. No se incorpora ninguna plantilla, diccionario de preguntas ni regla sobre el detector auxiliar.

La inferencia sigue siendo libre. Se medirán aperturas y cierres, adiciones y omisiones, contenido y contrastes con los mismos controles de la [comparación principal](SLT_V6_PROTOCOL.md). No se elegirá un modelo por TEST. La reutilización de clips no constituye evidencia independiente adicional. Esta comparación sirve para estimar el efecto de corregir el aprendizaje de los signos y verificar si afecta a las conclusiones sobre GNM.
