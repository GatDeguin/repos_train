# T41 — Resolución temporal en LSA-T natural

## Pregunta y alcance

¿Conservar una secuencia a 16 Hz aporta información útil para asociación visual con subtítulos, frente a reducir el mismo clip a 48 cuadros? Se comparan dos representaciones nuevas con la misma arquitectura, inicialización, cohorte y supervisión. El resultado no certifica traducción libre, comprensión general, señas individuales ni funcionamiento incremental.

T34 queda como referencia histórica. T41 cambia el significado de las diferencias temporales, introduce duración en todos los brazos y usa máscaras propias. La diferencia T41–T34 no aísla únicamente cantidad de cuadros. Entre los dos brazos T41 también cambia la escala física de las convoluciones por paso; se trata de una comparación de representaciones temporales.

## Datos congelados

- Padre: T34, run 46975608010, artifact t34-continuous-audit.
- Snapshot de código base T40: b48ec8987320f81d5bc111a90171c2840a548d6b.
- Commit productor de los pesos T34: 6c9b01625f88b1570913d034e8d1a4c24ba03818.
- GloSL LSA-T: revisión 2d50746aac2d6640a5d955e26264424b93401a28.
- Anotaciones SHA-256: 4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb.
- FIT: intentar los 4.150 clips admitidos y usados por T34; exigir al menos 98% de recuperación. Todos los brazos usan la misma intersección y los mismos hashes. No sustituir faltantes.
- CAL: los 72 pares admitidos históricos de TRAIN. DEV: los 119 pares admitidos históricos; exigir recuperación completa.
- No seleccionar una cohorte nueva por soporte a 16 Hz. La admisión histórica se verifica con los 48 índices originales.
- TEST no se adquiere ni se usa para ajustar, seleccionar o evaluar.
- Los paneles CAL/DEV ya fueron usados por investigaciones anteriores: no son validación ciega nueva. Un solo slot de pose no certifica identidad ni alineación lingüística.

## Intervención

Se conservan los 104 puntos xy y las máscaras booleanas de T34, procedentes de los 543 puntos de GloSL. No se describe como H553.

La normalización anatómica por hombros es por cuadro y se mantiene. Las velocidades se calculan antes del muestreo sobre la secuencia nativa, buscando antecedentes a horizontes mínimos de 1/16 y 1/4 segundos y dividiendo por el intervalo real observado. Se incluyen el desplazamiento local respecto de muñecas/ancla facial, las máscaras y log(duración).

- fixed48: los mismos índices históricos, rint(linspace(0,F-1,48)), incluso sus repeticiones.
- physical16: cuadros existentes más próximos a una grilla de 16 Hz, con extremos y sin duplicados. Sin interpolación, recorte temporal ni límite de longitud adicional.
- Ambas vistas preservan su soporte completo y usan máscaras propias por clip.
- Padding separado de landmark faltante; GroupNorm, atención, MIL, media, máximo y capas intermedias excluyen padding.

## Aprendizaje y controles

Dos semillas: 411202 y 411203. Cuatro condiciones por semilla: cada vista con geometría y con un control entrenado sin geometría. Ocho ajustes, seis épocas cada uno.

Todos parten de los mismos pesos T34 continuos y ajustan todos sus parámetros. Vocabulario histórico fijo; prior de frecuencia recalculado sobre FIT común. Batch real 16 y cuatro pares auxiliares por actualización. Las agendas usan un RNG independiente de dropout y se guardan; mismos clips, pares y actualizaciones dentro de cada semilla. No se iguala tiempo de cómputo: se registran cuadros procesados y duración.

Objetivo común: BCE con corrección de ponderación positiva, contraste con múltiples positivos dentro del lote, ranking léxico de pares y márgenes de asociación. Selección por mínima BCE ponderada en CAL; empates favorecen la época anterior. Sin búsqueda posterior de temperaturas o umbrales en DEV.

Controles de evaluación del mismo modelo visual: geometría nula, estática, desordenada dentro de máscaras idénticas e invertida. Las intervenciones se aplican antes de recalcular velocidades. Los controles estático/invertido no son negaciones lingüísticas universales. El control nulo conserva longitud, máscaras y duración.

## Verificación previa

Pruebas ejecutables de: paridad sin padding con T34, invariancia a padding y compañeros de lote, padding no finito oculto, gradientes, lags físicos con distintos fps, pérdida completa de geometría bajo control nulo, preservación de máscaras e índices. CI rechaza pruebas omitidas. Son fixtures sintéticos de ingeniería.

## Lectura del resultado

Publicar por semilla y grabación:

- Pares estrictos, asignación y soporte léxico.
- Aciertos top-1 y top-5 brutos.
- Top-1/top-5 del vocabulario menos frecuente, definido sólo en FIT: frecuencia documental entre 6 y 12%, al menos tres grabaciones.
- Comparación visual–control propio, tanto control entrenado como intervención del mismo modelo.
- Diferencias emparejadas 16 Hz–48 cuadros y costo.

El bootstrap por grabación es descriptivo. No elegir un modelo por DEV ni presentar subida de aciertos exclusivos causada por caída del control como mejora real. Mantener los checkpoints y registros aunque el resultado sea negativo.

Sólo se publica audit_t41/: pesos, protocolos, hashes y resultados. Las poses fuente, videos, subtítulos completos y cache privado quedan fuera del artefacto.

