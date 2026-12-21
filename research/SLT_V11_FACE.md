# V11.1 · ¿Ayuda el movimiento relativo del rostro?

Ensayo auxiliar posterior a la evaluación visual V11. No cambia sus pesos, umbrales ni resultados. Se agotan los ensayos de esta ronda tras una pasada de cada pliegue. Sólo se usa TRAIN. Reservar los paneles externos para un protocolo posterior.

## Contraste

La descripción global y por tercios podría borrar oscilaciones de corta duración. Medir si el cambio de geometría de nariz, cejas, párpados, boca y orientación relativa predice cuándo el texto en español contiene una negación o una pregunta. Dos explicaciones rivales son la pose o tendencia de una emisión y la duración con faltantes del seguimiento. No se presupone que una marca de subtítulo se corresponda con un gesto particular.

Usar las 6.744 poses verificadas, el reparto por emisiones en cinco partes de V10.1 y sus pares disjuntos de duración similar dentro de emisión. Definir los pares sin mirar el texto. Para cada una de las dos etiquetas de V6, usar los pares con una sola marca de esa clase y puntuar si el clip marcado recibe mayor puntaje que su compañero. Empates a 1e−8 valen medio. Cada predicción se hace antes de comparar y sin conocer al compañero. Umbrales y decisión separados por eje. No se recupera la frase en este ensayo.

## Modelos y decisión

Regresión ridge con intercepto y columnas normalizadas sólo en el ajuste de cada pliegue. Penalización de V11, 0,1 por el número de filas. Base de 865 características visuales. Candidato que agrega variaciones y cambios de sentido a distancias de 1, 2, 4 y 8 muestras en torno a los ojos con escala ocular. Sin atravesar huecos del seguimiento. Comparar con disponibilidad y duración, con etiquetas permutadas dentro de emisión, con las mismas características faciales adicionales calculadas tras permutar los cuadros válidos y con el bloque facial solo. Semilla 61112 para barajado y remuestreo. Un ajuste por rama y pliegue, sin optimización posterior. Presupuesto de 10 minutos en CPU y 4 GB para el proceso.

Para avanzar a una localización visual específica de un eje se requieren al menos 60 pares de 10 emisiones, 55 % de aciertos, ventaja de 3 puntos sobre la base, superar los controles de disponibilidad, etiquetas y desorden temporal, y que el percentil 2,5 de la ventaja sobre la base sea positivo en 5.000 remuestreos de emisiones. Informar también resultados por pliegue y al quitar cada emisión. Si el resultado es insuficiente, descartar esta incorporación a V11. Cualquier éxito sería asociativo y exploratorio. La extensión no puede habilitar subtítulos o validación humana.
