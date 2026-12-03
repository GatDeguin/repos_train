# T49 y T49-C — cierre verificado, 3 de diciembre de 2026

**Decisión: conservar T43-C-N como componente perceptivo experimental y no
promover T49 como traductor.** La retirada de proxies anatómicos conserva
la ventaja de reconstrucción; la generación de texto no supera de forma
consistente al control entrenado sin coordenadas.

Ejecución: [47027163645](https://github.com/GatDeguin/repos_train/actions/runs/47027163645),
commit ejecutado `e913d90a6b88d175428322f7b434ca5724f39172`, resultado `success`.
El código, siete pruebas, smoke de la red real, entrenamiento, evaluación y
auditoría de proxies finalizaron. El ZIP del run tiene SHA-256
`eb7566d7e3d7cde28caf85d5fdabdfb6315cb306489b6d59747fb14f90428017`.

## Traducción natural LSA-T: cuatro modelos entrenados

Cohorte histórica exacta: 1.023 FIT / 144 CAL / 238 DEV, grabaciones
disjuntas 43 / 6 / 7. Dos semillas, ocho épocas por brazo, CE idéntica,
207.041 parámetros entrenables y misma inicialización/agenda por semilla.
Selección exclusiva por CAL y congelación previa a adquirir DEV. No TEST.

| Semilla | WER visual | WER nuisance CE | Exactas visual | Salidas visuales distintas | Pares estrictos visual |
|---|---:|---:|---:|---:|---:|
| 491203 | 99,8621 % | 98,0149 % | 0/238 | 2 | 0/119 |
| 491204 | 99,4486 % | 99,8070 % | 0/238 | 7 | 1/119 |

Menor WER es mejor. Media entre semillas: visual 99,6554 %, nuisance
98,9109 %. El promedio de las semillas empeora frente al nuisance en las
siete grabaciones. La mejora frente al LM congelado por sí sola no acredita
aporte visual ni comprensión.

El barajado altera 32.849/33.503 cuadros (98,0479 %) y conserva exactamente
las máscaras y duración. El WER global queda idéntico al original en ambas
semillas; cambia el hash de la generación de 0/238 y 6/238 clips. Hay
sensibilidad limitada a las coordenadas, pero no una ventaja de traducción
consistente atribuible al orden temporal. La inversión también cambia
máscaras y no es un control exclusivo de coordenadas.

Apagar sólo los logits del prior, conservando sus estados ocultos, da WER
222,39 % y 345,46 %, con cero EOS en ambas semillas. Es una ablación
diagnóstica, no otro candidato seleccionado. El peso aprendido del prior
en los modelos visuales es 1,13478 y 1,13488.

El cambio elimina la cota de logits de T46 y agrega un control CE pareado.
También cambia la fusión textual y el presupuesto de entrenamiento; no
identifica por sí solo el efecto causal de quitar el tope. T48 se refería
a la secuencia canónica de tokens, no a todas las tokenizaciones capaces
de producir el mismo texto.

## Reconstrucción perceptiva: ventaja conservada bajo ablación

Nueve checkpoints T43-C-N originales, tres semillas, 826 ventanas de 220
clips y siete grabaciones. MAE en unidades de la normalización del modelo,
no en distancia física.

| Condición | MAE relacional | MAE coordenadas | Reducción |
|---|---:|---:|---:|
| Antes | 0,222435074 | 0,261241278 | 14,8545 % |
| Retirar homólogo del dedo oculto | 0,222420415 | 0,261275165 | 14,8712 % |
| Retirar los tres proxies de esa mano | 0,222548609 | 0,261707320 | 14,9628 % |

La intervención principal elimina 3.180 observaciones en 530 ventanas.
Conserva la ventaja en 7/7 grabaciones y 21/21 combinaciones semilla por
grabación. Las 296 ventanas de medio/anular permanecen idénticas en MAE y
RMSE para los nueve modelos. La diferencia máxima en los MAE originales
reinferidos frente al archivo histórico es 5,96e-7.

La ventaja media se conserva; existen cambios individuales que se
compensan. El promedio absoluto del cambio por ventana es 0,00103943 y
el máximo 0,01039002. No se concluye independencia absoluta del proxy,
oclusiones naturales, comprensión semántica ni funcionamiento en cámara.

## Integridad y verificación

El auditor independiente T49 verificó hashes y recalculó métricas desde
filas y matrices guardadas. WER se recalcula desde distancias de edición
registradas; no puede reconstruirse el texto a partir de sus hashes.
CER, chrF++ y BLEU siguen siendo mediciones del productor. El runner sí
comparó inferencia del cabezal restaurado con el entrenado, con diferencia
cero en 1.474.560 valores de comprobación. Estas cuentas no son tamaños de
muestra estadísticos.

Por separado se cerró la identidad del cache LSA64: 3.200 IDs, 2.944 NPZ
legacy + 256 reextraídos, con SHA
`27cb2e8033f61816a41f110967808b1418a594516895e60932b0e6bafd7dc3b2`.
Se verificó geometría en 2.560 TRAIN+DEV y se conservaron opacos los 640
TEST. Ese corpus no forma parte del entrenamiento T49 ni equivale a LSA
natural. El cache completo mantiene su condición privada.

## Continuidad: próximo trabajo sin repetir esta iteración

T48, T49, T49-C y la auditoría de identidad LSA64 quedan cerrados. No hay
trabajo T49 en ejecución ni promoción a V6.2. El siguiente experimento
debe probar transferencia desde el encoder T43-C-N nativo, con entrenamiento
conjunto perceptivo y semántico y control nuisance pareado, conservando la
reconstrucción anatómica. T45 usó KP79 histórico y no resolvió esta prueba.
No equiparar palabra a seña ni añadir reglas por palabra. Declarar
explícitamente qué subconjunto se usa y no presentar el DEV histórico
como validación nueva. La integración nativa todavía no fue ejecutada
por este run.
