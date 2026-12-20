# SLT-LSA · Experimento 3 de traducción continua

## Preguntas antes de puntuar el panel de prueba

1. ¿Aumenta el F1 de las traducciones libres al sumar 1.536 clips de las mismas grabaciones TRAIN?
2. Con la misma ampliación, ¿mejora el resultado si la representación visual se entrena para aproximar la representación de los subtítulos en español?
3. ¿Aporta información el orden de las señas? ¿El modelo evita agregar o perder negaciones y cantidades en frases nuevas?

Se mantiene la separación de grabaciones del catálogo de LSA-T. El panel adicional se definió por identificador, exclusión de paneles previos y grabación. Las cinco grabaciones de prueba ya se exploraron en etapas anteriores. No se conoce la identidad de cada señante. Las referencias de las noticias pueden diferir del mensaje visual.

## Entrenamiento y comparación

- **initial3** usa 938 ejemplos y supervisión de frases. Hay video en 598 clips.
- **plus3** es la corrida principal. Usa 2.474 ejemplos y supervisión de frases. Hay video en 678 clips. La ampliación alterna secuencias de hasta 6,5 segundos y secuencias mayores. Se conservan 50 grabaciones TRAIN. El cambio de datos conlleva más pasos de optimización, un vocabulario aprendido distinto y una proporción menor de clips con RGB.
- **base3** comparte con plus3 corpus, pesos iniciales, orden, tokenizador, arquitectura y entrenamiento. Se elimina la pérdida de alineación con el codificador de español.
- **trajectory_rank** y **trajectory_pose** son las dos referencias de la serie previa. Se usan sus pesos históricos sin volver a ajustarlos.

Se entrena cada adaptador nuevo durante 26 épocas, con semilla 191228 y lotes de hasta 40. Se conservan 32 intervalos temporales. Una rama estima qué palabras aparecen en algún intervalo del video con supervisión de secuencia completa para palabras presentes en al menos ocho clips de ajuste. La predicción de subpalabras, la generación de texto y esa rama comparten el codificador visual. Los 384 valores objetivo por subtítulo proceden de [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42), congelado y ejecutado localmente. Se usa la media con máscara, longitud máxima de 128 piezas, centrado sobre cada grupo de ajuste y similitud coseno. La pérdida bidireccional con objetivos suaves tiene peso 0,32. El decodificador usa la señal visual y el prefijo que él mismo genera. El codificador de español no se invoca en cámara.

## Evaluación

El desarrollo adicional usa 85 secuencias de ocho grabaciones, con los puntos corporales, faciales y de manos. El panel TEST de 100 secuencias usa 20 clips por grabación con RGB y puntos. Los registros se emparejan por duraciones contiguas dentro de cada grabación, sin umbral. Se guardan hipótesis y sus huellas antes de calcular los indicadores. Las huellas SHA-256 de la concatenación ordenada de claves en la selección previa a los emparejamientos son las siguientes.

| Grupo | SHA-256 |
|---|---|
| 1.536 altas TRAIN | `79170925fc935597eb22d57e1a31a706500094ed4793b701997a775ded592b69` |
| 85 DEV | `3d70974e05ef85502f663bebaf5de26e3232441ea9aaea99ace828768554e8ba` |
| 100 TEST | `306ab31be2023e733b9cff89f6f420576d621e4f9ab551a0cadd97b088d97a95` |

El indicador primario es el F1 medio de palabras en generación libre. Se informa junto con coincidencia exacta, WER, aparición y omisión de marcadores, errores en dígitos y F1 al quitar palabras presentes en al menos el 10 % del TRAIN ampliado. Este último filtro también quita algunas palabras relevantes como «no», que se auditan por separado. Para comparar F1 se invierte el signo de las diferencias por grabación en las 32 combinaciones posibles. Es un diagnóstico exploratorio con cinco bloques. La conclusión sobre generalización requiere grabaciones y personas independientes.

Se comparan la señal original, el intercambio de clips del mismo origen, una imagen fija, la inversión del orden, la señal vacía, la supresión del canal transferido y la eliminación de la geometría directa. La mejora sobre un blanco por sí sola no prueba comprensión temporal. Los 50 pares se miden además por F1 de los textos generados y por probabilidad de asignar las referencias con prefijos conocidos. La semejanza semántica calculada con el mismo codificador de textos que intervino en el ajuste es un diagnóstico auxiliar con sesgo potencial. La elección entre referencias y la presencia léxica no acreditan traducción libre. Ningún resultado de estos diagnósticos activa subtítulos por defecto.
