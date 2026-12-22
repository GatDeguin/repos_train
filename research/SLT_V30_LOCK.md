# V30 · Cierre previo a inferencia externa

La unidad estadística es la grabación completa. Se admitieron tres tomas de una misma producción. Los subtítulos de evaluación se transcribieron y sellaron en un circuito aparte. Cada pasada recibe por separado dos rastreos intercalados del mismo video. Se filtra la imagen antes de extraer las poses. Ni el entrenamiento ni el decodificador usan texto de la reserva. No se ha generado aún ninguna hipótesis externa.

## Ajuste y elección

Se entrenaron dos lectores de secuencias con atención y un banco de correspondencias locales sobre 1.069 ejemplos de desarrollo histórico para ajuste, con 486 fragmentos de LSA-T TRAIN y 583 fragmentos de 21 signoguías. Parte de la supervisión es OCR débil. La segunda ejecución desde el paquete V29 y los subtítulos de entrenamiento reprodujo las huellas de ajuste. El vocabulario es cerrado por palabra y la composición del texto es libre. Se evalúan documentos enteros sin pausas provistas por subtítulos.

Se seleccionó la variante long entre siete según la media de F1 de contenido menos 0,35 por WER en las cuatro guías históricas separadas para desarrollo. Usa ventanas contiguas en torno a 6,88 segundos, haz de cuatro, sin opciones de respuesta ni búsqueda de frases completas. Los aciertos antiguos de V29-E se verifican por separado.

## Criterios operativos

Para cada semilla y el conjunto se contrastan la hipótesis contra el prior sin memoria visual y la concordancia con las otras guías. Para reclamar transferencia, al menos dos guías deben mejorar ambas métricas frente al prior, cada guía debe preferirse a las otras dos por ambas métricas y la ventaja media de F1 debe llegar a 0,05 frente a cada control, incluyendo inversión y mezcla. Se publicarán los valores por control aunque el criterio falle. Los mínimos narrativos del protocolo se miden también por separado. Sólo una coincidencia íntegra sin cambios críticos certificaría en automático la ausencia de agregados. Una paráfrasis con diferencias requiere otra evidencia. Las cuentas de términos sin coincidencia son indicadores de riesgo, no juicios semánticos.

Un diagnóstico secundario sellado antes de la apertura evalúa si el puntaje visual de una palabra de contenido es mayor durante sus placas que fuera de ellas. Requiere tres menciones en ejemplos de ajuste y al menos una placa sin ella. Promedia AUC por tipo y compara con rotaciones del documento y controles. Se guarda el vector de todo el vocabulario cada 0,96 s sin conocer la referencia. Este diagnóstico depende de la alineación de las placas, no constituye traducción y no puede promover el modelo.

## Huellas SHA-256 del cierre

```
2d9826e7dce884e152a08e93bdb4f88f10e1e639ad61ed53a5145c4ea21bafe8  lock.json
6c2ec085d92b51d890eec7eba538e1d31987de60e4ef233e731109028a37917f  fit.json
bb0def985c8451810459a27ee9fb66baab0cb53533cf1cff4b95d3a772f4604a  lex.json
084233d0ed9b54f7f60223a91b4c4d3278ff71330edc1800b26883a0a0d7b2b3  dev.json
d5e3a1bbed53d91401ce0950a4e188dc89d3a37e48a4a2caf78557fa81e8e5f2  ref_hashes.json
```
