# T52: objetivo contrastivo de fuente, con CE emparejada

## Hipótesis y alcance

T52 prueba si añadir una pérdida de discriminación de fuente mejora la fidelidad
del decoder directo, manteniendo arquitectura, representación y cohorte de T51.
La comparación se fija antes de ejecutar. No hay búsqueda de hiperparámetros ni
selección por controles. El resultado puede ser negativo; un cambio en CAL no
autoriza una promoción de V6.2 ni abrir TEST.

Base documental: `f6ac4f77c818da69fb68bcd699393ca5be1e84cb`, árbol
`a3397f5af64dc05275e4ad7a2bc24dc697c6ce29`. El productor T51 fue
`e5b82fc3a8f65728b4c029cc2554be23a82adb0a`; sus fuentes de entrenamiento permanecen
sin cambios en la base documental. Rama prevista: `lsat-t52-source-contrast`.
Este documento describe una prueba pendiente, no sus resultados.

## Matriz experimental fijada

| Elemento | Valor |
|---|---|
| Modelos | CE y CE + contraste × relation/raw/nuisance × 2 semillas = 12 |
| Semillas | 511203 y 511204 |
| Arquitectura | Clase Net de T50/T51, 216.144 parámetros con vocabulario 1.024 |
| Fuente | 48 posiciones del clip completo, 873 canales T51, máscara explícita y reloj nativo |
| Datos | Todos los 4.150 FIT y los mismos 144 CAL históricos; 43 y 6 grabaciones disjuntas |
| Tokenizador | BPE entrenado solo en FIT, configuración y hash exactos de T51 |
| Entrenamiento | 12 épocas; batch32; AdamW lr0,002, weight_decay0,004, clip de gradiente1 |
| Agendas | Mismos buckets y orden T51; hashes verificados; cada FIT una vez por época |
| Selección | Mínima NLL de tokens de CAL con fuente original; empate exacto: primera época |
| Techo de generación | max(90, máximo target FIT completo con EOS), debe reproducir123 |
| Referencias T42 | Pesos congelados visual/language, tokenizador propio y techo original90 |

No se cambia cadencia, ancho, número de parámetros, número de épocas o tasa de
aprendizaje. La representación observa el clip completo: no demuestra inferencia
continua ni latencia de cámara. Ninguna identidad de señante se infiere a partir
de las grabaciones; sus identificadores siguen desconocidos.

## Objetivo

Ambas ramas optimizan la CE original de T51 sobre **la misma fuente original**.
Esa CE suma las NLL de los targets válidos de todo el batch y divide por el
número de tokens, incluyendo EOS y excluyendo PAD. Se conserva el target
completo: no se trunca para acelerar el contraste.

La rama contrastiva añade, con coeficiente fijo1:

`mean_anchor softplus(mean_token_NLL(positivo_común) − mean_token_NLL(negativo_común))`.

Para cada anchor, ambos términos contrastivos reciben exactamente sus mismos
prefijos y target completo con EOS. La media interior es por target/anchor; la
exterior pondera cada anchor por igual. El término CE conserva su normalización
original por todos los tokens, que puede asignar distinto peso a targets largos.
Se ejecutan el forward CE original y un forward contrastivo con positivos y
negativos concatenados. No hay dropout ni BatchNorm en la arquitectura original.

## Pares fijados sin scores de modelo

Antes de entrenar se elige un donor por cada uno de los4.150 anchors FIT. Su
referencia, después de la limpieza T51, debe ser distinta. Se prefieren donors
de la misma grabación; si no existe ninguno con referencia distinta, se usa el
resto de FIT. Dentro del grupo elegible se minimiza:

`abs(log(duración_anchor/duración_donor)) + abs(log(longitud_target_anchor/longitud_target_donor))`.

La longitud incluye EOS y excluye BOS. Los empates se resuelven por el SHA256 de
`anchor_ID + NUL + donor_ID`. No se usan scores, geometría, soporte de manos o
resultados para elegir, rechazar o cambiar pares. Donors distintos de referencia
no constituyen contradicciones semánticas certificadas; pueden ser paráfrasis o
contener hechos parcialmente compartidos.

La máscara de ambos contrastes es `anchor_mask AND donor_mask`; el reloj y la
duración son los del anchor en ambos. El positivo usa sus posiciones y el
negativo las posiciones del donor, enmascaradas a cero fuera de la intersección.
Por lo tanto, nuisance recibe **bytes de features idénticos** en positivo y
negativo. Su pérdida adicional debe ser log(2), con gradiente numéricamente nulo.
No se sustituye esta computación por un cero programado.

Se guardan el plan y recibos de hashes/estadísticas de igualdad, sin posiciones
ni referencias en claro. Pares sin soporte común o sin manos comunes permanecen
en el denominador y en CE, con conteos explícitos. Las fuentes se adquieren una
sola vez, se verifica su SHA y se reutiliza el cache en las12 condiciones.

## Congelación, evaluación y límites

Todos los12 checkpoints se seleccionan y se escriben primero. `frozen.json`
registra sus hashes y que la generación y el ranking pareado aún no se abrieron.
Una guarda comprueba conjunto exacto de nombres, hashes de pesos y protocolo.
Solo después se construyen los pares CAL y se ejecutan ranking, generación y
controles. No se selecciona ni ajusta el objetivo por sus resultados.

El ranking CAL informa sobre los144 anchors: NLL positiva y negativa por target
completo, wins/ties/losses, crédito `(wins+0,5*ties)/144`, margen y desglose por
grabación. Tolerancia fija para ties:1e-6 NLL. Es discriminación condicional con
teacher forcing; no es exactitud de traducción ni prueba de contradicción.
Nuisance debe dar144 ties; cualquier violación aborta con evidencia parcial.

Se conservan los ocho controles T51: original, geometría cero, estático,
shuffle, mask_shuffle, invertido, fuente equivocada y vacío. Se evalúan generación
greedy completa, chrF++, BLEU, WER/CER, exactos, EOS y métricas por grabación;
Top1/3/5 y macro-F1 de subpalabras se etiquetan explícitamente como teacher
forcing, sin confundirlos con Top-k de señas. El gate se ejecuta en original,
cero y vacío, con cobertura, abstenciones y precisión exacta condicional. Ese
gate comprueba integridad geométrica; no es calibración de fidelidad semántica.

Se recargan T42 visual y language con su vista/tokenizador propios. Las NLL de
tokenizadores diferentes no se comparan directamente. V6.2 y el candidato RGB
son clasificadores aislados de otra tarea, por lo que no se inventa una medición
de traducción de esos modelos. Los resultados de CE original de T51, obtenidos
en otro job, tampoco sustituyen las seis CE reentrenadas aquí.

CAL fue usado históricamente y para seleccionar checkpoints: no es una reserva
ciega ni un banco de nuevos señantes. Se descarga y parsea el CSV completo
versionado de anotaciones antes de filtrar IDs; se declara ese acceso. Solo los
targets FIT/CAL autorizados se usan en entrenamiento, selección y evaluación.
No se abren recibos, geometría o métricas DEV/TEST. No hay BERTScore disponible ni
auditoría factual visual certificada: negación, números, referentes, omisiones y
alucinaciones siguen requiriendo evidencia específica. Un mejor ranking, solo,
no satisface la meta semántica.

## Pruebas y ejecución

Los tests locales NumPy/stdlib comprueban selección de pares, denominadores,
máscaras/reloj compartidos, igualdad nuisance, guardas de freeze y exportación
parcial sin plaintext. Las respuestas de red de los tests de relay son fixtures
explícitas, no una ejecución real de GitHub.

El smoke PyTorch real es obligatorio en CI antes de adquirir fuentes. Ejecuta
ambos caminos reales de optimización T51 y T52-CE sobre un fixture plenamente
visible, con idénticas semillas/agendas, y exige pesos, NLL seleccionada y época
exactos. Comprueba gradiente contrastivo nuisance<1e-6, sensibilidad geométrica,
EOS, padding, causalidad de targets y contratos heredados. Su entrenamiento de
fixture se etiqueta como prueba de software; no cuenta como entrenamiento LSA.

Runtime y Actions conservan los pins T51; runner estándar público
ubuntu-24.04/Python3.13,3 hilos PyTorch y timeout60min. Cada rama CE conserva su
trabajo; cada rama contrastiva añade dos vistas al forward/backward. Se espera
aproximadamente el doble de forwards/backwards de entrenamiento respecto de
una ejecución de12 modelos CE, y unas cuatro veces los de6 modelos T51; no se
promete duración exacta. El proceso registra pared, CPU y RSS medidos. Si excede
el tiempo o falla una adquisición, el experimento no se declara completo.

## Transporte privado y recuperación

No se suben artifacts ni caches de Actions. Los únicos artifacts descargados
son los padres T41/T42 existentes y hash-verificados. Las coordenadas quedan en
un directorio separado del runner, transitorio, excluido del ZIP. No se afirma
su persistencia. Referencias, predicciones y pesos salen solo en un ZIP cifrado
con el receptor RSA3072 existente y AES256GCM; no se dispone de la clave privada
en el runner. Se preserva el formato/AAD heredado. El exportador verifica el
presupuesto **24.000.000 bytes de envelope** antes de emitir; una violación falla
explícitamente sin truncar evidencia ni recurrir a plaintext. Fallos normales
guardan un único export parcial, que no equivale a experimento completado.

El mismo workflow incluye ocho jobs relay, con concurrencia máxima4 y
`if: always()`, dependientes de `T52 research`. Solo recuperan su log existente
por GitHub REST, verificando repo, run, commit, intento y productor único
completado. El token solo viaja a la API de GitHub; el URL firmado se abre con
request nuevo anónimo y sin redirecciones posteriores. El original tiene un
límite **32.000.000 bytes**; cada fragmento registra offsets, SHA y chunks.
Reconstrucción exige las ocho partes compatibles, contiguas y con SHA global
exacto. No se descifra, entrena ni adquiere corpus en los relays. Sus pruebas
no demuestran que el conector podrá recuperar cualquier tamaño futuro.

Los hashes finales de fuentes y pruebas están en
`research/t52_prelaunch_manifest.json`. Resultados, pesos o mejoras de T52 solo
podrán afirmarse cuando existan recibos de la ejecución real y su recuperación.
