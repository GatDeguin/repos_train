# T49 — logits sin tope y comparación CE equivalente

## Problema y decisión

T48 verificó que el residual `prior + 2*tanh(delta)` de T46 impide
alcanzar la secuencia canónica de tokens de referencia en 938/1.023 ejemplos
FIT y 139/144 CAL, incluso suponiendo correcciones ideales. Esto no prueba
imposibilidad de producir el mismo texto con otra segmentación en tokens.
Aumentar el tope sólo desplaza
esa restricción. La decisión de esta continuación es eliminarlo mediante
un nuevo cabezal entrenable, con un único peso no negativo del prior.
El peso y el cabezal se aprenden en FIT; CAL sólo selecciona el checkpoint.

Se evaluaron tres caminos: ampliar el tope (conserva la restricción),
reentrenar todo el traductor (mezcla el cambio con otra optimización) y
añadir logits sin tope con un control CE equivalente. Se ejecuta el tercero
para corregir el defecto y medir el aporte visual con un control equivalente.
T49 también modifica la fusión textual y usa ocho épocas y dos semillas;
sin un brazo acotado idéntico no se atribuirá una diferencia frente a T46
exclusivamente a eliminar el tope. La integración del encoder perceptivo T43-C-N
queda como experimento distinto; este piloto conserva la entrada T42.

## Diseño fijado antes de DEV

- Cohorte T42 exacta: 1.023 FIT, 144 CAL, 238 DEV histórico; grabaciones
  disjuntas 43/6/7; sin TEST. No representa todo LSA-T ni una evaluación ciega.
- Mismos hashes de poses nativas, anotaciones y tokenizer; 104 puntos,
  16 Hz físico, coordenadas, máscaras y duración como T42.
- Dos semillas: 491203 y 491204. Ocho épocas por brazo, batch 24.
- Dos brazos CE: visual y nuisance sin coordenadas. Misma capacidad,
  inicialización, agenda, optimizador y criterio de selección. El control
  conserva exactamente máscaras, longitud y duración.
- Cabezal de 96 dimensiones, atención a memoria visual y representación
  textual congelada. Logits aprendidos sin saturación, sumados al prior
  multiplicado por `softplus(weight)`. Inicialización: salida aprendida
  cero, peso 1. El LM permanece congelado. Encoder visual no causal;
  se trata de traducción offline, no de funcionamiento incremental.
- Elegir el mínimo CAL NLL en cada brazo/semilla. Congelar los cuatro
  checkpoints antes de adquirir DEV. No seleccionar una semilla ganadora.
- Generar desde BOS, sin referencia ni opciones en la entrada; mismo
  máximo de tokens definido previamente con FIT. Medir WER, CER, BLEU-4,
  chrF++, EOS, cantidad de salidas distintas, exactitud, media por grabación
  y asociación de pares. NLL con referencia es un diagnóstico separado.
- En cada checkpoint visual seleccionado: original, zero, static, shuffle
  y reverse. Informar qué proporción de cuadros cambió y si se conservaron
  las máscaras. Ablación de los logits del prior a cero sólo diagnóstica,
  sin selección; conserva las representaciones textuales congeladas y
  por eso no es un brazo «sin lenguaje».
- No promover por superar sólo al LM congelado: exigir ventaja consistente
  frente al nuisance entrenado y controles destructivos. Un resultado
  positivo en este DEV histórico aún requiere validación semántica nueva.

## Auditoría perceptiva T49-C

La reconstrucción T43-C-N ocultaba articulaciones de mano, pero podía
dejar visibles proxies del pulgar, índice o meñique en los puntos de pose
corporal 17–22. Se comprobará la reproducción de sus 826 ventanas DEV y
se retirará el proxy homólogo durante el hueco, por igual en cada modelo.
Una ablación adicional retira los tres proxies de esa mano. No hay nuevo
entrenamiento ni uso de TEST; retirar contexto válido no se interpretará
como prueba de fuga. Se usan los nueve checkpoints originales y los mismos
NPZ ya adquiridos por T49; la auditoría falla si sus hashes no coinciden.

## Verificación y conservación

La regresión de alcance de logits falla con el combinador acotado y pasa
con el nuevo. El smoke de la red real verifica capacidad de superar un
prior, padding, aislamiento de tokens futuros, rechazo de fuente vacía,
sensibilidad geométrica sintética y gradientes finitos con LM congelado.
Se repite inferencia desde pesos guardados. Estos fixtures son pruebas
de software y no evidencia lingüística. El rechazo de fuente vacía refiere
a cero cuadros válidos; no certifica abstención con cuadros sin manos.

El artefacto contendrá pesos de cabezales, hashes, protocolo, agenda y
estadísticas por clip/grabación. No se exportan poses, videos, subtítulos
completos, generaciones completas ni claves. La instalación V6.2 y main
quedan fuera de esta rama de investigación.
