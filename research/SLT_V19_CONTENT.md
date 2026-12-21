# V19-C · Cambio de contenido dentro de una fórmula

Prueba exploratoria posterior a la [comparación principal](SLT_V19_PROTOCOL.md). Ya se conoce que V19 acertó 24 de 28 equivalencias y los 55 cambios de familia en las dos vistas, pero sólo uno de ocho cambios de tema. El comparador reajustado de V18 reconoció esos ocho cambios. Usar este conocimiento para diseñar una variante convierte esos paneles en desarrollo histórico. Se preserva el resultado del protocolo anterior.

## Intervención

Mantener la extracción de cada versión. Concatenar la comparación de la trayectoria corporal de V19 con la comparación de los canales ocultos de V18, primero en toda la toma y después sólo en la mitad final de su secuencia de ventanas. Estandarizar en el conjunto de ajuste como en V19 y multiplicar cada bloque por la raíz de 56 dividido por su número de atributos. Aplicar la misma regresión logística con pesos no negativos y regularización y equilibrar clases.

Añadir al ajuste pares que cambian de tema si las dos emisiones son de TRAIN y no forman parte de las dos que se evalúan. Conservar la exclusión también en el desafío de tema y entre tríos. Informar la cantidad que queda en cada caso. Como ablación entrenar la misma combinación sin esos negativos adicionales. Congelar una única configuración para ambas extracciones. No reajustar después de observar la transferencia.

## Contraste añadido

Se eligieron cuatro tomas admitidas antes de consultar su distancia. Dos contienen un agradecimiento y dos, un agradecimiento con despedida. En la primera clase se admite la diferencia de énfasis de «muchas». Son cuatro emisiones y seis comparaciones, dos de igual función y cuatro con una despedida adicional. No se presume que el fondo, el contexto, la realización del agradecimiento o la persona sean idénticos. Usar videos completos de 16 Hz, incluido el margen original, porque el agradecimiento más breve tiene 1,45 segundos de subtítulo y los modelos requieren al menos 24 muestras. La duración es una posible explicación rival. Incluir sus resultados por separado. No sumar este panel al principal.

Retirar las cuatro emisiones juntas de todo ajuste. Verificar que ninguna aportó datos al preentrenamiento de los comparadores reajustados. Aplicar V17, V18, V19, V19-C con y sin los pares de tema, los controles de duración, cobertura y la mezcla temporal. Volver a extraer de los cuatro MP4. Contar por separado las dos equivalencias y los cuatro cambios. Para considerar que esta distinción amerita una confirmación independiente, exigir ambos tipos de acierto en todos los pares de las dos rutas y superar al control de duración. No hay evaluación humana ni autorización de salida de texto.
