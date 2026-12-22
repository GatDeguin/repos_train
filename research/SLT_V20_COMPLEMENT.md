# V20-B · Qué aporta la posición de las manos

Prueba posterior al [protocolo V20](SLT_V20_PROTOCOL.md). Se conocen los resultados de seis anuncios, de los cuartetos y de la ruta de archivo. En los seis anuncios el detector de desplazamiento acertó tres tomas, la postura media cinco. En los cuartetos V20 agrupó cuatro de seis, igual que mezclar el tiempo. Los resultados principales quedan fijos. Toda esta extensión es de desarrollo sobre material ya observado.

## Referencia temporal

Añadir a V20 un segundo banco con la posición media por ventana de 16 pasos, normalizada respecto de hombros. Estandarizar las dos matrices de similitud con el entrenamiento, concatenarlas con igual peso y ajustar la misma regresión logística. Aplicar idéntica partición, ventanas, contraste de energías y controles de V20. Comparar contra posición local sola, desplazamiento local solo, media global de la postura y mezcla temporal. Si la combinación no supera a la posición en las dos extracciones y no presenta pérdida específica al retirar ventanas en cuatro de los seis anuncios, no atribuir ventaja al movimiento. Verificar por separado los 40 casos con una emisión excluida, los seis con exclusión conjunta de cinco emisiones y las franjas de subtítulos disponibles.

## Correspondencias de contenido

La mayoría de los pares de entrenamiento vienen de tres fórmulas. Repetir la comparación dando a cada clase igual masa de pares de fórmulas y de cuartetos mediante replicación exacta en el ajuste. Comparar contra retirar del ajuste las fórmulas. En una sensibilidad adicional retirar los cuartetos cuarto y quinto del ajuste por alertas de baja visibilidad o contraste. Mantener sus predicciones separadas. No elegir pesos ni umbrales por los resultados. Entre otras verificaciones, un único control de alta resolución reintenta los videos con pose no apta al procesar todos los cuadros, sin reducir tamaño ni modificar el umbral de visibilidad. Si la calidad vuelve a fallar, mantener la abstención. Nunca sustituir una predicción de la segunda ruta por la de archivo.
