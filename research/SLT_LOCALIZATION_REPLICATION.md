# SLT-LSA · Réplica exploratoria en desarrollo

El primer panel reveló un sesgo del localizador con CTC. Elige el tramo final en 474 de 495 consultas. Proponer siempre el final también recupera el único acierto estricto. Por eso se agrega este diagnóstico tras observar TEST, antes de puntuar un conjunto distinto. No reemplaza el resultado original.

Se usan 14 clips de cada una de siete grabaciones DEV, ajenas al ajuste y a las cinco grabaciones de TEST. Se excluyen las selecciones históricas de desarrollo y duraciones de hasta 1,2 segundos. Se ordena por el hash de «replicate4/» seguido del identificador, se toman los primeros 14 por grabación y se forman parejas por duración contigua. Huella del panel de 98 clips en orden de análisis `a26f83501883f39de8fc0865c2e909d767f51eaaf1887ab118ea29e7500a99c9`.

Se congelan todos los modelos. Para cada uno de los dos localizadores se evalúa la propuesta original y la propuesta centrada. En esta última, a cada una de las cuatro filas de puntuaciones máximas se le resta su media sobre las 458 palabras antes de elegir el tramo de cada palabra. Es una corrección del mapa, no un cambio del texto generado. Se incluye como referencia la predicción constante del último tramo.

Para cada propuesta se compara la especificidad media con la que se obtendría usando el mapa del otro clip del par para esa misma palabra. El texto, las intervenciones y el verificador se mantienen en el clip original. Las diferencias se promedian dentro del clip y por grabación. Se informan los resultados por grabación, la concentración temporal y los aciertos estrictos en generación libre. Un cambio del mapa sin mejora verificable en texto libre no acredita traducción. Se trata de una réplica de diagnóstico en desarrollo, sin una nueva prueba final.
