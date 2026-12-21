# V11.2 · Recuperación asistida de dependencias en español

Ensayo exploratorio. Se fija antes del ajuste. Solo TRAIN de V11. Se usan
5.191 clips de 40 emisiones para ajustar y 1.553 de otras 10 para evaluar.
El pliegue interno ya se usó en el desarrollo del generador. No se abren
paneles históricos. El plan fija los hashes antes del primer paso.

- El único dato del clip que recibe el predictor es el multiconjunto de
  (palabra, rol) de referencia sin orden, puntuación, índices ni cabeza.
  Se reconstruye primero desde recuentos. Las cabezas supervisan el ajuste.
  No hay identificación de homógrafos mediante la respuesta.
- Una red de punteros sin posiciones usa palabra, terminaciones, rol y
  atención al contexto. Puede copiar una forma desconocida o elegir vacío.
  No permite que una aparición se elija a sí misma. Se suman probabilidades
  de formas iguales. Los dependientes idénticos reparten sus elecciones con
  cociente de votos p/(1 + veces ya elegida), con empate lexicográfico.
- Semilla 11201, CPU de un hilo, AdamW, 18 épocas como máximo, sin selección.
  Tope de ajuste 180 s de CPU. Se interrumpe antes de 175 s y se informa el
  número de pasos. Se conservan las últimas ponderaciones.
- Comparar con frecuencia V11 recalculada solo sobre el ajuste (inventario
  de al menos cinco clips y dos emisiones, sin regla se usa vacío), frecuencia
  sin filtro de inventario sobre el mismo ajuste y todas las cabezas vacías.
  El mismo generador V11 real congelado recibe los eventos en cada caso.
- Medidas principales descriptivas en las 1.553 filas y en las limpias de
  semantic11.py. Aciertos por intersección multiconjunto dentro de cada clip
  sobre vínculos de referencia no vacíos, también para rol neg. F1 medio de
  bigramas V11, WER y pares semánticos V8 crudos y canónicos con los mismos
  pares de duración y exclusiones, sin reemparejar. Controles de identidad
  e inversión. Se reportan todos los resultados, sin selección de modelo.
- El analizador spaCy usado en las etiquetas también participa en V8. El
  ensayo conoce las palabras y roles del subtítulo. No prueba traducción
  visual, generalización a otros paneles ni aptitud para uso real.

Antes del primer paso, el control de entradas encontró cuatro etiquetas de
ajuste físicamente imposibles por la segmentación de formas como 50kg. Se
conservan esas cuatro palabras en el ajuste y se enseña cabeza vacía. En
evaluación se cuenta cada vínculo original aunque no sea representable.
El intento abortado durante la construcción de etiquetas queda en preflight.
