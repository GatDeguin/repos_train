# SLT-LSA · Unidades visuales recurrentes

## Pregunta

¿Un movimiento corto que se repite en grabaciones distintas ayuda a distinguir y a generar una palabra de contenido en un mensaje nuevo? El éxito exige información en la traducción libre. Elegir entre dos palabras ya conocidas en un análisis posterior es una tarea más simple.

## Datos

Se usa el catálogo fijado de LSA-T. Se conservan las 50 grabaciones de entrenamiento y se excluye la grabación de tres clips del contraste histórico. Hay 2.474 ejemplos iniciales y una ampliación prevista de 4.270 secuencias de puntos, ordenadas por hash. Las 678 entradas con recortes de manos y rostro se mantienen. Las demás cuentan con posiciones y movimientos. Se compararán los modelos en el mismo conjunto de ajuste. Se informará el número de archivos verificados antes de cada entrenamiento.

El desarrollo usa los 98 clips de siete grabaciones de la serie 4. La prueba principal usa 120 clips nuevos de cinco grabaciones TEST. Se excluyen los paneles anteriores y los ejemplos históricos de Agua. Se eligen 74, 32, 8, 4 y 2 por hash, sin buscar expresiones concretas. Dentro de cada grabación se ordenan por duración y se emparejan vecinos. La huella de las claves concatenadas es `f373b44dd897754b528323b73b6e92aee017af54eb8cf3688d0f4b835b38340c`. El reparto es desigual. Además de los promedios por clip, se publicará la diferencia media de F1 por grabación, con el mismo peso para las cinco. Las grabaciones ya se usaron con otros clips en investigación. No se afirma independencia por persona.

## Intervención

Se compara un traductor con evidencia temporal local contra otro con el mismo generador y sin esa supervisión. Se incorporan ventanas de duración física fija con movimiento y forma de manos, postura y rostro. Los candidatos a unidad tienen tres o más caracteres, aparecen en ocho o más referencias de entrenamiento, como máximo en el 10 % de ellas y en al menos tres grabaciones. Cada palabra tiene un vector aprendido. En las ternas de entrenamiento se busca similitud entre activaciones locales de dos grabaciones con la misma palabra y se contrasta un ejemplo de la propia grabación sin ella. No se suministran tiempos de las señas ni se impone el orden de la referencia al localizador.

Los dos modelos de cada comparación utilizan el mismo tokenizador de palabras completas entrenado en TRAIN. El vocabulario es finito y se medirá su cobertura. Se conservarán también los modelos anteriores con subpalabras como referencias históricas. Los ajustes exploratorios se permiten en desarrollo. La configuración definitiva se fijará antes de puntuar TEST.

## Mediciones

Se guardarán primero los textos libres y las puntuaciones léxicas de todas las unidades, sin presentar referencias al modelo. La métrica principal es F1 de palabras excluyendo aquellas presentes en al menos el 10 % de las referencias de ajuste, con el mismo conjunto de exclusión para todos los modelos en cada panel. Importan tanto la diferencia frente al control entrenado sin supervisión local como la diferencia frente al video del otro lado del par. También se medirán F1 completo, WER, frases exactas, cifras y negación sobre el texto íntegro. Se inspeccionarán la inversión temporal, la imagen fija, la señal vacía y la eliminación de la rama de video transferida.

Para cada par se mide si una palabra candidata exclusiva de una referencia recibe mayor puntuación en su propio clip. Los empates aportan medio punto. En los pares con marcadores a ambos lados, se compara además la asignación conjunta y se cuenta si el texto libre emitió ambos marcadores correctos sin el opuesto. Se elige por lado el término exclusivo menos frecuente de TRAIN, con desempate alfabético. Se informan por separado los pares sin marcadores utilizables. El contraste auxiliar usa las referencias después de la generación y no equivale a traducir.

Un sesgo hacia un tramo fijo o una diferencia debida a la duración no deben interpretarse como localización comprobada. Se comparará la distribución temporal y se ocultarán ventanas del original antes del codificador temporal. La prueba estricta exige que el texto libre contenga la palabra en la señal real, la pierda al ocultar su tramo y la mantenga en las otras tres intervenciones. Se contará el mismo resultado al usar el mapa del otro clip. Los errores de significado impiden promover una versión a subtítulos automáticos.
