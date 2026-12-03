# Revisión independiente previa a ejecutar T51

## Dictamen

No se encontró un bloqueo material de código o privacidad en el snapshot revisado. Se puede publicar en la rama aislada y ejecutar los gates del workflow. El smoke real de PyTorch/SentencePiece debe pasar antes de comenzar el entrenamiento, como exige el workflow. Esta revisión no constituye una ejecución de T51 ni un resultado de traducción.

Snapshot principal: `tools/t51_direct_translation.py`, SHA-256 `9b0f510937d48eeafdca15301741bca24e38c6906359a52df5b78892b35d143f`.

Workflow: SHA-256 `b6515fb55ea511439e9ec61836781525ed6290fb677f24398e334b0d894ff568`.

Base declarada: commit `24e2c48f32ea452bd802d6f28a876a06e96db618`; rama destino `lsat-t51-direct-full-fit`. La revisión no modificó las fuentes de implementación ni publicó o despachó ejecuciones.

## Comprobaciones ejecutadas localmente

- Los nueve tests de la implementación pasaron en una ejecución independiente: seis contratos NumPy de features/agenda y tres de exportación/errores. Estos últimos cargan por AST las funciones reales y sustituyen solamente el cifrador; no simulan entrenamiento.
- El auditor `audit_t51_prelaunch_contracts.py` pasó 137 comprobaciones, incluidas 120 sobre features sintéticas y verificación de recibos históricos, IDs y grabaciones.
- Se verificaron los nueve hashes y tamaños del manifiesto de implementación. `source_manifest_check.json` identifica todos los archivos revisados.
- El auditor de transporte real con datos sintéticos verificó cifrado y parseo de envelopes de 101 bytes y 11.000.000 bytes de plaintext. El segundo emitió 14.820.867 bytes, por debajo de 16.000.000. Un plaintext de 12.000.000 bytes fue rechazado antes de emitir el envelope.
- No se leyó una clave privada, no se descargaron ejemplos ni anotaciones nuevas para esta revisión y no se ejecutó inferencia PyTorch o entrenamiento local.

## Particiones, selección y causalidad

FIT comprende los 4.150 recibos admitidos de T41, distribuidos en 43 grabaciones. CAL comprende los 144 recibos de T42, distribuidos en seis grabaciones. Se verificó que no comparten IDs ni grabaciones. Los hashes de los recibos son respectivamente `1590c744cc90a3b880e13035ca58b76df5a4771cc708396fb4792bf9d07c75bd` y `e3c9972cb44bfd9302b6c45484a5b261a6842f185e2d1c7fd231e465d3fc3e24`.

CAL es histórico y reutilizado. Separación por grabación no demuestra separación por señante; no hay identidades de señante que permitan certificar esa afirmación.

Los IDs y recibos se congelan antes de adquirir geometría. El entrenamiento usa únicamente FIT. Las agendas se derivan de longitudes de targets FIT, con permutación exacta por época y batches de hasta 32. Para 4.150 IDs y 12 épocas corresponden 1.560 actualizaciones por modelo. El mismo orden se reutiliza entre representaciones de cada semilla.

Los seis modelos usan la misma clase Net de T50, 216.144 parámetros y el mismo tokenizer nuevo. Cada entrenamiento reinicia la semilla y se exige igualdad del digest de inicialización entre brazos. El checkpoint se elige por mínimo NLL de tokens en CAL, con primera época en caso de empate. Los seis checkpoints se congelan antes de evaluar generación libre o controles.

El batch conserva cada secuencia BOS + target + EOS completa; solo añade padding al final. La pérdida recibe logits para prefijos y targets desplazados una posición, ignorando PAD. No se detectó acceso a tokens futuros en la generación. Las funciones de generación nueva y del baseline reciben fuentes, modelo, tokenizer y límite; no reciben las referencias.

La revisión estática del smoke añadido comprobó que ensaya longitudes distintas, conservación de EOS, invariancia de logits válidos y pérdida al añadir PAD, y aislamiento frente a futuros targets. Su ejecución real queda pendiente del runner, que la exige antes de entrenar.

## Representación y tiempos

La representación conserva los 873 canales y 82 relaciones de T50. Las posiciones de puntos no observados se anulan; las relaciones requieren que sus dos extremos estén observados. La derivada requiere máscara válida en ambos frames y dt estrictamente positivo. Los intervalos repetidos reciben velocidad cero y máscara de derivada falsa.

Esto resuelve un caso presente en los recibos históricos: 13 clips FIT tienen menos de 48 frames nativos, con mínimo de 39. El muestreo fijo de 48 repite algunos timestamps. Ningún clip CAL tiene menos de 48 frames; su mínimo es 90. La revisión con datos sintéticos cubrió diez longitudes nativas, incluido un único timestamp, y confirmó que cambiar arbitrariamente coordenadas ocultas no altera las features.

El modelo sigue siendo offline: usa 48 muestras de un clip completo, duración final y un estado inicial que resume toda la secuencia. La causalidad de las convoluciones y del decoder de texto no vuelve causal al sistema de captura completo. La latencia que pueda medirse en T51 no certificará cámara en tiempo real.

## Tokenizer y comparadores

El tokenizer nuevo se ajusta solo con FIT, con cobertura de caracteres 1.0, byte fallback y normalización identity después de la limpieza NFC/casefold/espacios ya declarada. Se congela su hash antes de verificar CAL. El roundtrip de FIT y CAL exige igualdad exacta y ausencia de UNK; un fallo detiene el experimento, sin descartar ejemplos ni reentrenar con CAL. El smoke incluye un carácter Unicode fuera del corpus sintético de entrenamiento.

El problema detectado inicialmente en el comparador se corrigió: T42 mantiene su tokenizer, sus pesos, su vista physical16 y su límite histórico de 90 tokens. El límite del modelo T51 se obtiene únicamente del máximo target FIT nuevo, con mínimo 90, y queda documentado separadamente. Los NLL de token entre vocabularios diferentes no se comparan; las métricas de texto se calculan contra las mismas referencias originales.

Los controles conservan las máscaras y tiempos según el contrato declarado. Los donantes de fuente incorrecta tienen referencias normalizadas diferentes y se eligen después del congelamiento. Eso no certifica oposición de significado ni transforma una mezcla artificial de coordenadas/máscaras en un video lingüísticamente válido.

## Acceso a anotaciones y privacidad

El programa descarga y parsea el archivo global de anotaciones fijado por hash. El lector heredado materializa filas fuera de FIT/CAL antes del filtro. El código y protocolo finales declaran esta realidad y no afirman que jamás se leyeron esos bytes. Solo los IDs permitidos pasan a fitting, selección, predicción o evaluación; no se detectó uso de targets DEV/TEST para decisiones del experimento. No se adquiere geometría DEV/TEST ni se leen sus recibos de adquisición.

Los textos completos, tokenizer y pesos se empaquetan dentro del ZIP cifrado. El cache de coordenadas está en otra carpeta y el exportador no lo recorre. El log normal contiene protocolo, conteos, métricas agregadas y hashes. Las excepciones se describen por fase, clase y hash; no se imprime su mensaje, que podría contener texto o URLs sensibles.

En un fallo del experimento se intenta una sola exportación parcial, con estado `partial_failure` y salida 1. En un fallo de exportación no hay reintento ni salida en plaintext. `T51_COMPLETE` se emite solo tras exportación completa exitosa. La marca `T47_ENVELOPE_COMPLETE` certifica terminación del transporte y también puede existir en un paquete parcial: para declarar éxito debe verificarse además `T51_TRANSFER.status=complete`, `T51_COMPLETE` y el estado del job.

El límite de 16 MB corresponde a las líneas del envelope Python. No incluye todos los demás logs del job ni los timestamps agregados por Actions. El ZIP real todavía debe pasar ese guard; la estimación previa de pesos no sustituye la comprobación final.

## Reproducción y límites pendientes

Actions está fijado a commits completos. Las versiones principales de dependencias están fijadas; el patch de Python 3.13, packaging y dependencias transitivas no están bloqueados por un lockfile. El runtime registra versiones resueltas, GITHUB_SHA y hashes de implementación, lo que permite documentar esa variación. Los archivos históricos T50 siguen sin modificaciones.

Pendientes de ejecución externa: instalación, smoke PyTorch/SentencePiece, hashes de adquisiciones reales, igualdad observada de inicialización, agendas efectivas, mínimos CAL, recarga de pesos, todas las métricas, tiempos/recursos y cifrado del ZIP final. La revisión no atribuye éxito a ninguno de esos pasos todavía.

No hay resultado semántico nuevo, evaluación ciega ni decisión de promoción. Las métricas posteriores de CAL deben interpretarse como validación histórica utilizada para seleccionar. V6.2 LSA64 y su candidato RGB resuelven otra tarea y no se pueden comparar con este experimento por sus porcentajes de exactitud aislados.

## Reproducción de las comprobaciones locales

Desde el directorio de revisión:

```bash
python audit_t51_prelaunch_contracts.py
python audit_t51_envelope.py
python -m unittest discover -s ../repo_files/tests -p 'test_t51*.py' -v
```

Los dos auditores propios aceptan rutas por argumentos y emiten evidencia sin textos de corpus. `privacy_review.md` contiene la revisión paralela de las rutas de log/transporte.
