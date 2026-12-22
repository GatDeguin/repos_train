# V31 · ¿Dónde se expresa una diferencia y cómo se conserva en español?

Cierre de diseño del 22 de diciembre de 2026, sobre c76fef0. La unidad de transferencia es una grabación. El objetivo es traducir las dos oraciones de un contraste natural dentro de una narración, identificar sin conocer el subtítulo qué movimiento las distingue y evitar agregados. Siguen desactivados los subtítulos públicos y la validación con personas.

## Hipótesis y controles

Un localizador entrenado con etiquetas débiles de presencia y evidencia por intervalo puede distinguir expresiones que el traductor de V30 confundía. Alternativas rivales son el uso de duración o estilo de producción, y la asociación de una misma postura o pausa con todas las palabras de una placa. Se exige preferencia por la evidencia propia frente a la otra grabación y frente a controles temporales, de observación, duración, señal estática y frecuencias. Se mide también qué sucede si se reasignan las etiquetas de entrenamiento.

## Desarrollo

Se permite reconstruir los 1.069 ejemplos de entrenamiento de V30, sin DEV ni TEST oficiales. Las cuatro guías históricas de desarrollo separadas en V30 y las tres del Cabildo son diagnósticos de desarrollo, nunca una nueva confirmación. Se debe conservar el resultado de V29-E en el panel histórico y el registro original de V30. La búsqueda de contrastes en los subtítulos históricos no acredita alineación. El candidato aprenderá a clasificar presencia de palabras y a proponer intervalos. Se permite combinar su evidencia con el generador libre anterior sin reescribir a mano la respuesta. La hipótesis cruda, una posible abstención y la frase de referencia son tres registros distintos.

Se permiten variantes de localización aprendida con manos, rostro, torso y su combinación. Dos semillas 3101 y 3107. Máximo 20 minutos CPU y 6 GiB por ajuste. La elección en desarrollo debe quedar registrada antes de inferir en material nuevo. Examinar en particular la negación y sus distractores, cantidades y referentes. Para evaluar una palabra se informa cobertura de ejemplos y vocabulario. Si la referencia no ofrece un contraste o la señal no lo distingue se registra como limitación. Una pregunta no se acredita sin modalidad y contenido.

## Reserva y orden de operaciones

- Buscar grabaciones en LSA ajenas a las fuentes ya usadas, sin seleccionar por respuesta del modelo. Rechazar grabaciones grupales enteras, relevos, discontinuidades en la toma y dudas. Se admite una toma única entre placas de presentación y créditos gráficos sin personas, documentando el recorte sin usar texto para elegir frases. Si hay más de una persona real visible en el archivo se excluye entero. Inspeccionar alertas del detector y muestras de todo el video independientemente de la inferencia. Controlar copias, revisión de las versiones anteriores y solapamiento con el ajuste.
- Procesar únicamente la persona con poses, sin audio, títulos, subtítulos, opciones, tiempos de placas ni información de otra consulta. Mantener las referencias aparte y registrar su origen. Congelar código, pesos, criterios, umbrales y lista de tomas antes de las predicciones de confirmación. Sellar las hipótesis antes de comparar con textos o abrir las referencias. Lo que se modifique después sólo puede usarse como desarrollo.
- Un resultado por grabación. No sumar semillas, vistas ni ventanas. Comparar WER, F1 de contenido, frases interiores exactas, polaridad, preguntas y cantidades, errores de añadidos y abstenciones. Inspeccionar qué parte de la respuesta conserva el predicado. La coincidencia literal se evalúa normalizando espacios, puntuación y mayúsculas sin quitar tildes. Un acierto de localización respecto de la placa no identifica por sí solo una seña.

## Criterio de demostración

Se requieren al menos dos grabaciones inéditas de una persona por toma. El par debe conservar una proposición de base y cambiar un solo atributo de significado comprobable. Se exigen ambas frases completas correctas y en el orden indicado por cada video, cero contenido inventado en las emisiones aceptadas y coincidencia en las réplicas. La ubicación debe elegirse sólo desde señal visual. Intervenir esa zona tiene que afectar selectivamente el atributo traducido y conservar el resto. Alterar zonas de la misma duración y actividad distante debe conservarlo. Exigir pérdida del acierto conjunto en los controles carentes de señal. La medición global de narración conserva además los mínimos de V30. Una manipulación de poses no constituye un video natural nuevo.

Si no hubiera par admisible, no se sustituirá con recortes de una grabación conocida. Se documentará la búsqueda y se continuará con diagnósticos históricos. Un resultado de desarrollo sólo habilita la prueba siguiente.
