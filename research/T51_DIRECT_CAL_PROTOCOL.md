# T51 — traducción directa: FIT completo congelado y CAL histórico

## Estado y propósito

Protocolo previo a la ejecución. Este archivo no comunica resultados de T51.
Se conservarán V6.2 y los candidatos anteriores; T51 no puede promover un modelo
ni abrir TEST. El trabajo se publica en una rama experimental aislada del cliente.

T50 mostró que el decodificador directo puede aprender su pequeño conjunto FIT.
La única diferencia textual compartida por sus cuatro modelos visuales se
atribuyó a una representación perdida por el tokenizador T42, no a evidencia
visual insuficiente. A la vez, el control de máscaras/duración memorizó gran
parte del mismo conjunto. Eso no demuestra generalización semántica. T51 amplía
el entrenamiento, preserva controles de igual capacidad y evalúa grabaciones
separadas antes de considerar otro banco.

## Datos fijados y exclusiones

Se usarán todos los **4.150 clips FIT admitidos, de 43 grabaciones**, del
[run T41 47000420051](https://github.com/GatDeguin/repos_train/actions/runs/47000420051),
artefacto `t41-third-seed-audit` 15672840192, commit productor
`7bea9be17ebe85f866963f5a0d66eea84c6632dd`. Su recibo FIT tiene SHA256
`1590c744cc90a3b880e13035ca58b76df5a4771cc708396fb4792bf9d07c75bd`.

CAL contiene los **144 clips congelados de seis grabaciones distintas**, del
[run T42 47009060797](https://github.com/GatDeguin/repos_train/actions/runs/47009060797),
artefacto `t42-reference-audit` 15675570594, commit productor
`6cd36e54bcb8af9e874d814e6dcb59425ccfa62a`. Su recibo CAL tiene SHA256
`e3c9972cb44bfd9302b6c45484a5b261a6842f185e2d1c7fd231e465d3fc3e24`.

El programa verifica hashes exactos de protocolos, recibos, tokenizador y pesos
necesarios, además de las exclusiones por ID y grabación. Guarda selección y
agenda antes de adquirir geometría. Exige recuperar todos los IDs; no reemplaza
fallos ni selecciona según predicciones. El descargador heredado aplica límites
de frecuencia y verifica cada pose contra el hash de su recibo padre.

La fuente es LSA-T en revisión `2d50746aac2d6640a5d955e26264424b93401a28`;
anotaciones SHA256 `4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb`.
El archivo global se analiza únicamente para buscar los IDs FIT/CAL permitidos.
No se usan captions, arrays, recibos de adquisición ni predicciones de DEV/TEST.
Descargar los ZIP padres no equivale a evaluar sus otros contenidos: la lectura
del programa es una lista permitida explícita. La reserva TEST de 814 clips y
cinco grabaciones registrada por separado continúa cerrada.

CAL ya tiene historia de uso y ahora selecciona checkpoints. No es un banco
ciego. Separar grabaciones no certifica identidades de nuevos señantes.

## Modelos, texto y entrenamiento

La arquitectura es la clase `Net` exacta de T50, cuya fuente conservada tiene
SHA256 `6a8a193ad7ad1cbc7ab976c0c7679f5892c7c779b3aad426ce0c27db61dc3f35`.
Se entrenan desde cero seis modelos: semillas 511203 y 511204, cada una con
relaciones geométricas, coordenadas duplicadas de igual capacidad y control de
máscaras/reloj/duración sin geometría. Cada modelo tiene **216.144 parámetros**,
873 entradas, dos convoluciones causales y GRU con atención. El pooling y la
atención acceden al clip completo: es traducción de clip, todavía no streaming.

El único cambio de tokenizador se fijó antes de entrenar: BPE1024 aprendido
exclusivamente de los 4.150 textos FIT, cobertura de caracteres1, byte fallback,
normalización identity tras limpieza NFC/casefold/espacios y PAD/BOS/EOS/UNK
0/1/2/3. Se exige roundtrip exacto para todos los FIT antes del entrenamiento;
luego se comprueban todos los CAL sin reajustar el vocabulario. No se trunca
ningún target ni su EOS. Se conserva el modelo de tokenizador cifrado.

Son 12 épocas, batch32, AdamW lr0,002, weight decay0,004 y norma máxima de
gradiente1. Las agendas por semilla y las inicializaciones son idénticas entre
los tres modos. Buckets de 16 batches ordenados por longitud reducen padding;
cada época contiene todos los IDs exactamente una vez. Cada checkpoint se
selecciona por el menor NLL por token CAL, con primer empate, y se verifica su
recarga. Los seis checkpoints se congelan antes de generación libre y controles.

Se muestrean48 posiciones por clip. Si hay menos frames nativos, los timestamps
duplicados tienen velocidad cero y máscara de derivada falsa; no se simulan
velocidades ni nuevos frames. Se guardan los índices/denominadores de muestreo.

## Evaluación y comparadores

Generación greedy sin recibir referencias. El límite T51 es
`max(90, mayor número de tokens objetivo FIT incluido EOS)`, fijado antes de
inferencia CAL. T42 visual y LM se recargan y reevalúan sobre estos mismos144
clips con sus propias vistas physical16, pesos y tokenizador. Conservan el
límite exacto90 de su `frozen.json`. Igualar cantidades de tokens entre dos
vocabularios no iguala capacidad semántica de salida; ambos límites se informan,
con EOS y denominadores. No se compara NLL entre vocabularios. T42 también difiere
en capacidad y cantidad de FIT: los controles igualados son los seis modelos T51.
No se reejecutan T49 ni el clasificador aislado V6.2 en esta prueba de traducción.

Cada T51 se evalúa con original, cero geométrico, estático, shuffle conjunto,
shuffle de coordenadas conservando máscaras, reverso, fuente incorrecta y vacío.
La fuente incorrecta usa una referencia distinta, preferentemente de la misma
grabación, conservando máscara/reloj del ancla; no certifica significado opuesto.
Se mide el cambio de frames y conservación de máscaras/reloj. Para original,
cero y vacío se ejecuta además la puerta de integridad geométrica **antes** del
decoder y se cuentan despachos/abstenciones. Esa puerta no calibra fidelidad.

Se guardan WER/CER con numeradores y denominadores, chrF++, BLEU, coincidencia
exacta, EOS, diversidad, métricas por clip/grabación, Top1/3/5 y macro-F1 de
subtokens teacher forced, cobertura/precisión exacta condicional de la puerta,
latencia por lote, CPU y memoria. Top-k de subtokens no es reconocimiento de
señas. Los textos privados permiten recalcular métricas y auditar errores después.
BERTScore, fidelidad de hechos y errores críticos no se declararán medidos si no
se realizan. Un cambio de CAL por sí solo no demuestra mejora semántica robusta.

## Evidencia, recuperación y costos

Se preservan seis pesos, tokenizador, recibos, protocolo, agendas, historia,
selección, predicciones/referencias privadas y manifiesto SHA256 en un ZIP cifrado
RSA-OAEP/AES-GCM con el destinatario T50. El límite previo es **16.000.000 bytes de
logs cifrados**, mismo esquema de sobre. No se suben artifacts ni caches de
Actions, ni geometría del corpus. El programa registra commit efectivo, hashes
de fuentes y versiones. Workflow Linux CPU aislado, límite40 minutos, actions
fijadas a commits observados en T50. No cambia producción Windows/Python3.14.

Ante una excepción, se conserva lo ya escrito en `audit_t51` como evidencia
parcial cifrada, se informa clase/hash del error y se sale con código1. Nunca se
declara COMPLETE por un fallo, ni se imprime texto de la excepción o un fallback
plano. Un fallo de empaquetado termina sin reintentar un segundo sobre. Un corte
duro del runner puede impedir esta recuperación; no se promete persistencia
antes de verificar la transferencia y sus hashes.
