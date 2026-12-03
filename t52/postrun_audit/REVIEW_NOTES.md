# Revisión cruzada de la preparación T52

Esta revisión ocurrió antes de abrir artefactos o predicciones T52. Los módulos T51 heredados se mantuvieron intactos y se usan por hash. No se entrenó ni se hizo inferencia local.

## Hallazgos corregidos

1. El helper de decodificación T51 tenía una comprobación final fija de 7.200 secuencias. T52 necesita 14.112. Se creó `audit_t52_saved_decodes.py`: reutiliza la clase `RestrictedTokenizer` inmutable, verifica su hash/ruta y exige doce modelos × ocho condiciones × 144 clips, más dos baselines × 144 clips. No duplica los baselines. Las pruebas sintéticas rechazan una fila ausente y una condición extra de baseline.
2. La reconstrucción del plan CAL a partir de metadatos podía ser internamente coherente sin verificar su asociación con las referencias realmente evaluadas. El main ahora cruza los hashes de referencia del anchor y del donor con las referencias privadas por ID, sin imprimir texto. FIT mantiene el alcance declarado de hashes/metadatos sin abrir captions.

La relectura independiente confirmó ambas correcciones y no encontró otro error material de esquema o denominadores en el main, el wrapper o el diagnóstico léxico. La inspección fue solo de fuentes.

## Sensibilidad por grabación

A pedido del coordinador, se fijó antes de abrir predicciones una comparación descriptiva por semilla y modo para contraste−CE. El micro-WER por grabación divide sus ediciones diferenciales por sus palabras de referencia; al omitir una grabación se calcula `(delta_total − delta_grabación)/(palabras_total − palabras_grabación)`. Los seis llamados toman la pareja correcta. Multiplicar el cociente por 100 expresa puntos porcentuales. La fórmula fue revisada independientemente.

Los checkpoints permanecen fijos. No hay reentrenamiento, reselección, bootstrap, validación cruzada, intervalo de confianza ni prueba de significación. Se declaran seis grupos históricos; no se supone que 144 clips sean independientes o que cada grabación sea un señante distinto.

## Contratos de entrenamiento y pares

El auditor separado utiliza helpers T51 inmutables para shapes/finitud de safetensors y features. La lectura cruzada comprobó que sus doce nombres de modelo, campos de historia, pines de selección/agenda/tokenizer, normalización del ranking, máscara común, reloj reconstruido y regla de donantes coinciden con el productor publicado. La igualdad entre brazos nuisance se mide; no se presume que tolerancia de gradiente implique pesos idénticos.

Las pruebas sintéticas adicionales y sus resultados figuran en el recibo de preparación. Son comprobaciones de software sobre fixtures, no resultados de traducción. Los hashes finales de todos estos archivos se fijan en `PREPARED_SHA256SUMS.json` antes de usar el paquete real.
