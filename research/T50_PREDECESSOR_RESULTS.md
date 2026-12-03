# T50 — Resultados antecedentes y decisión de no promoción

## Decisión acumulativa

**No se promueve T49R ni T49.** T48 identificó una restricción matemática real, pero ampliarla en T49R o quitarla en T49 no produjo traducción fiel. T49-C aporta una comprobación útil del componente geométrico: la ventaja T43-C-N sobrevive al retiro de los proxies corporales examinados. Esa comprobación no es una mejora semántica ni una nueva versión de traducción.

Este registro consolida ejecuciones externas ya iniciadas y sus auditorías. No atribuye a este cierre entrenamientos nuevos, no abre TEST y no modifica V6.2. El siguiente diagnóstico T50 sobre 64 secuencias FIT debe leerse como una prueba de capacidad de aprendizaje; **no es holdout, validación ciega ni demostración de generalización**.

## 1. Fuentes fijadas

| Experimento | Ejecución | Commit productor | Fuente principal |
|---|---|---|---|
| T48: viabilidad del residual | [47024743597](https://github.com/GatDeguin/repos_train/actions/runs/47024743597) | `a5b2073e112cb38b526ceaf0d8cd80e94383c738` | [Protocolo T48](https://github.com/GatDeguin/repos_train/blob/a5b2073e112cb38b526ceaf0d8cd80e94383c738/research/T48_RESIDUAL_FEASIBILITY.md) |
| T49R: cap2/cap8 con pendiente inicial igual | [47026943644](https://github.com/GatDeguin/repos_train/actions/runs/47026943644) | `805d4a58f13c6b3f734395d6a581d1906512c115` | [Protocolo T49R](https://github.com/GatDeguin/repos_train/blob/805d4a58f13c6b3f734395d6a581d1906512c115/research/T49_CAP_PROTOCOL.md) |
| T49: logits sin tope | [47027163645](https://github.com/GatDeguin/repos_train/actions/runs/47027163645) | `e913d90a6b88d175428322f7b434ca5724f39172` | [Protocolo T49](https://github.com/GatDeguin/repos_train/blob/e913d90a6b88d175428322f7b434ca5724f39172/research/T49_UNBOUNDED_PROTOCOL.md) |
| T49-C: proxies anatómicos | Mismo run T49 | Mismo productor T49 | [Código de auditoría T49-C](https://github.com/GatDeguin/repos_train/blob/e913d90a6b88d175428322f7b434ca5724f39172/tools/t49c_proxy_audit.py) |

T49-C carga los nueve modelos del [productor T43-C-N](https://github.com/GatDeguin/repos_train/blob/86f6172fda76979bc0afcfa50a05882bb1a8b2bd/tools/t43c_native.py), run [47021826248](https://github.com/GatDeguin/repos_train/actions/runs/47021826248), sin volver a entrenarlos.

Los hashes de fuente y los heads consultados están en [T50_PREDECESSOR_SOURCE_PINS.json](T50_PREDECESSOR_SOURCE_PINS.json). [T50_PREDECESSOR_EVIDENCE.json](T50_PREDECESSOR_EVIDENCE.json) conserva referencias de artefactos y métricas resumidas. Son registros referenciales: no duplican ZIP, videos, poses o código del repositorio.

## 2. Denominadores que no deben mezclarse

Los experimentos reutilizan la cohorte T42; no representan todo LSA-T.

| Uso | Secuencias/clips | Grabaciones | Denominador adicional |
|---|---:|---:|---|
| FIT de T48/T49R/T49 | 1.023 | 43 | T48: 29.452 tokens objetivo, incluido EOS; 14.438 palabras |
| CAL de T48/T49R/T49 | 144 | 6 | T48: 4.437 tokens objetivo, incluido EOS; 2.049 palabras |
| DEV de T49R/T49 | 238 | 7 | WER: 3.627 palabras; BLEU: 4.212 tokens de referencia |
| DEV de reconstrucción T49-C | 826 ventanas de 220 clips | 7 | 6 instantes × 4 articulaciones × 2 coordenadas por ventana |

Los tokens del modelo incluyen EOS y usan el tokenizador BPE fijado. Las palabras WER y los tokens BLEU proceden de tokenizaciones diferentes. El MAE geométrico está normalizado por una escala de mano del prefijo; no son píxeles ni aciertos lingüísticos.

FIT/CAL/DEV están separados por grabación; **DEV ya se utilizó históricamente**. Siete grabaciones no acreditan siete señantes independientes. Todos los checkpoints de T49R/T49 se seleccionaron por CAL y congelaron antes de adquirir las poses DEV. TEST no se adquirió.

La pérdida FIT es media por secuencia; CAL NLL y la cota de T48 ponderan tokens. No comparar sus valores como si fueran una única función de pérdida.

## 3. T48: barrera real de expresividad, sin resultado lingüístico

Con `delta = 2*tanh(raw)`, la mejora relativa posible del logit objetivo frente a un competidor es menor que cuatro en aritmética real. Si ese competidor lleva una ventaja de cuatro o más bajo el prefijo correcto, ningún residual finito de esa forma puede hacer ganar al token de referencia.

T48 examinó únicamente FIT y CAL con el LM/tokenizador congelados: no descargó poses, no entrenó pesos y no evaluó DEV ni TEST. Resultados recuperados del log:

| Partición | Tokens bloqueados con cap2 | Secuencias con algún token bloqueado: cap2 | Cap4 | Cap8 |
|---|---:|---:|---:|---:|
| FIT | 4.813/29.452 | 938/1.023 | 55/1.023 | 0/1.023 |
| CAL | 980/4.437 | 139/144 | 15/144 | 0/144 |

El primer token estaba bloqueado en 165 FIT y 28 CAL; ningún EOS estaba bloqueado con cap2. Con cap8 no aparece esa obstrucción local en los tokens de esta cohorte observada.

**Alcance:** es una condición necesaria para igualdad exacta con una referencia bajo prefijos correctos y un oráculo que puede elegir correcciones independientes. No prueba que todas las traducciones válidas sean imposibles, que un residual compartido pueda alcanzar ese oráculo o que la barrera explique por sí sola el colapso. La cota NLL es un ínfimo, no rendimiento entrenado.

Fuente: [implementación T48](https://github.com/GatDeguin/repos_train/blob/a5b2073e112cb38b526ceaf0d8cd80e94383c738/tools/t48_residual_feasibility.py) y [run](https://github.com/GatDeguin/repos_train/actions/runs/47024743597).

## 4. T49R: ampliar el tope no resolvió el colapso

T49R comparó `cap*tanh(2*raw/cap)` con cap2 y cap8. Conserva salida inicial cero y derivada inicial 2. El cambio también modifica la optimización fuera del origen; no separa todos los efectos de capacidad y optimización.

Dos semillas (461202/461203), visual/nuisance × cap2/cap8, **ocho modelos de 205.824 parámetros entrenables**, cuatro épocas y 172 actualizaciones por modelo. Inicialización, agenda, CE, optimizador y criterio CAL pareados. El nuisance conserva longitud, duración y máscaras, sin coordenadas.

WER/CER son porcentajes; chrF++ y BLEU-4 usan escala 0–100.

| Semilla | Brazo | Tope | WER | CER | chrF++ | BLEU-4 | Salidas distintas / 238 |
|---|---|---:|---:|---:|---:|---:|---:|
| 461202 | Visual | 2 | 99,6416% | 91,7831% | 2,54019 | 0,01660 | 6 |
| 461202 | Visual | 8 | 99,6691% | 92,0802% | 2,58114 | 0,01750 | 8 |
| 461202 | Nuisance | 2 | 99,5037% | 90,7525% | 2,96808 | 0,02652 | 7 |
| 461202 | Nuisance | 8 | 99,5037% | 90,7061% | 2,96905 | 0,02594 | 6 |
| 461203 | Visual | 2 | 99,4486% | 91,7413% | 2,66741 | 0,01872 | 9 |
| 461203 | Visual | 8 | 99,5589% | 91,7181% | 2,78845 | 0,01994 | 10 |
| 461203 | Nuisance | 2 | 101,5715% | 93,3615% | 2,88628 | 0,02782 | 13 |
| 461203 | Nuisance | 8 | 100,3309% | 92,0384% | 2,91593 | 0,02459 | 14 |

**Exactitud de oración: 0/238 en los ocho brazos.** Cap8 agrega un error de palabra en la primera semilla y cuatro en la segunda frente a cap2 visual. Cambia solamente 8/238 y 11/238 hipótesis. Las salidas visuales promedian entre 2,18 y 2,32 palabras; las referencias, 15,24.

Los controles incluyen geometría cero, estático, inversión, desorden y otro clip de la misma grabación, longitud parecida y baja intersección léxica. Estas parejas no son contradicciones semánticas certificadas. El estático obtiene chrF++ superior al original en los cuatro modelos visuales; invertir o desordenar cambia pocas hipótesis. Una sensibilidad teacher-forced al origen correcto no equivale a traducción libre correcta.

Fuente: [código T49R](https://github.com/GatDeguin/repos_train/blob/805d4a58f13c6b3f734395d6a581d1906512c115/tools/t49_residual_caps.py), [protocolo](https://github.com/GatDeguin/repos_train/blob/805d4a58f13c6b3f734395d6a581d1906512c115/research/T49_CAP_PROTOCOL.md) y [run](https://github.com/GatDeguin/repos_train/actions/runs/47026943644).

## 5. T49: logits sin tope tampoco produjeron traducción fiel

T49 usa una cabeza sin saturación, atención visual y representación textual congelada, más un peso no negativo aprendible del prior. Dos semillas (491203/491204), visual/nuisance, ocho épocas. Las cuatro cabezas tienen **207.041 parámetros entrenables**, verificados en los archivos. Inicialización, agenda y CE coinciden dentro de cada semilla.

No es una repetición idéntica de T49R: cambian la fusión textual, cantidad de épocas y semillas. No atribuir toda diferencia entre ambos experimentos a eliminar el tope.

| Modelo | Ediciones WER / 3.627 | WER | CER | chrF++ | BLEU-4 | Salidas distintas / 238 |
|---|---:|---:|---:|---:|---:|---:|
| Visual 491203 | 3.622 | 99,8621% | 92,3866% | 2,19979 | 0 | 2 |
| Nuisance 491203 | 3.555 | 98,0149% | 90,5483% | 3,47535 | 0,02923 | 4 |
| Visual 491204 | 3.607 | 99,4486% | 93,2129% | 2,40219 | 0,01554 | 7 |
| Nuisance 491204 | 3.620 | 99,8070% | 92,2984% | 2,26124 | 0,01538 | 4 |
| LM T42 congelado | 3.623 | 99,8897% | 92,3634% | 2,20771 | 0 | 1 |

**Exactitud de oración: 0/238 en todas estas condiciones.** Visual empeora en promedio **+0,7444 puntos porcentuales WER** frente al nuisance. Un bootstrap pareado descriptivo de 50.000 remuestreos de las siete grabaciones, con las dos semillas entrenadas fijas, da **[+0,5007; +0,9262] puntos**. El promedio empeora en las siete grabaciones. Este intervalo es posterior y condicionado a un DEV reutilizado, no confirmación poblacional.

La asociación estricta visual es 0/119 y 1/119; la asignación conjunta es 72/119 y 79/119. Son diagnósticos con referencias suministradas, no denominadores de traducciones correctas.

El desorden cambia geometría en 98,05% de 33.503 cuadros y conserva máscaras/duración. Sin embargo, en 491203 no cambia ninguna hipótesis; la inversión tampoco. En 491204 cambian 6/238 y 23/238. La ablación sin logits del prior aumenta diversidad a 169/184 salidas, pero WER asciende a **222,39%/345,46%** y EOS queda en **0/238**. No es una mejora; además, conserva estados textuales congelados y no constituye un brazo sin lenguaje.

Fuente: [cabeza y evaluación T49](https://github.com/GatDeguin/repos_train/blob/e913d90a6b88d175428322f7b434ca5724f39172/tools/t49_visual_logits.py) y [run](https://github.com/GatDeguin/repos_train/actions/runs/47027163645).

## 6. T49-C: la mejora geométrica sobrevive al retiro de proxies examinados

Se reutilizaron los nueve pesos T43-C-N, sus ventanas y cache nativo exactos. Se retiró durante el hueco el proxy corporal homólogo del dedo, y por separado los tres proxies de la misma mano. No hubo entrenamiento ni nueva selección.

El control principal alteró 530/826 ventanas y retiró 3.180 puntos-tiempo observados. Las 296 ventanas de dedos medio/anular permanecen idénticas en los nueve modelos. El control amplio retiró 14.868 puntos-tiempo en las 826 ventanas.

| MAE, promedio de tres semillas | Original | Sin proxy homólogo | Sin tres proxies de esa mano |
|---|---:|---:|---:|
| Relaciones | 0,222435 | 0,222420 | 0,222549 |
| Raw de igual capacidad | 0,261241 | 0,261275 | 0,261707 |
| Nuisance | 0,362059 | 0,362071 | 0,362108 |

Relaciones sigue superando a raw/nuisance en **7/7 grabaciones** bajo ambas ablaciones. La retirada del homólogo cambia el MAE de relaciones en −0,00001466; retirar los tres, en +0,00011354. La auditoría no apoya que la ventaja dependa principalmente de esos canales.

El resultado sigue limitado a coordenadas de un extractor, ocultadas artificialmente donde se habían observado bien, con muñeca visible y duración conocida del hueco. No demuestra ausencia de todo atajo, oclusión física robusta o mejora lingüística. Eliminar contexto cambia también la distribución de máscaras; no interpretar automáticamente una caída como prueba de fuga.

Fuente: [auditoría T49-C](https://github.com/GatDeguin/repos_train/blob/e913d90a6b88d175428322f7b434ca5724f39172/tools/t49c_proxy_audit.py) y [modelo original T43-C-N](https://github.com/GatDeguin/repos_train/blob/86f6172fda76979bc0afcfa50a05882bb1a8b2bd/tools/t43c_native.py).

## 7. Evidencia recuperada y límites comunes

| Evidencia | Recuperación verificada |
|---|---|
| T48 | Log y código; no entrenó pesos ni produjo artefacto Actions |
| T49R | Artifact 15681194346, 7.729.091 bytes, 62 hashes internos, ocho checkpoints y dos inicializaciones |
| T49/T49-C | Artifact 15683015974, 4.192.122 bytes, 18 hashes internos, cuatro cabezas y reportes de ambos trabajos |

SHA-256 de T49R: `46c6c0c31af9c49a351c54cbc2e0a340b52cad67dc42e3c3fbc6be9ab7d12073`.

SHA-256 de T49/T49-C: `eb7566d7e3d7cde28caf85d5fdabdfb6315cb306489b6d59747fb14f90428017`.

Los residuales/cabezas requieren además el LM y tokenizador T42 originales. Los ZIP de resultados no los duplican. La conservación independiente y los hashes parentales se registran en el manifiesto de evidencia.

La auditoría T49R verificó 1.274 comprobaciones y 7.854 filas de 33 informes de generación. La auditoría T49/T49-C verificó 5.416 comprobaciones, 3.570 filas y 1.666 matrices. La reproducción de T43-C-N en T49-C difiere como máximo 5,96×10⁻⁷ en los errores por ventana de la referencia original. Estas son auditorías de integridad y aritmética; no una segunda implementación completa del traductor.

Persisten estos límites:

- T49R/T49 usan clip completo, convolución centrada y duración total: no son traducción continua causal ni prueba de cámara.
- No se midió latencia de extremo a extremo ni consumo en el equipo Windows del usuario.
- Se generan respuestas sin abstención calibrada. EOS significa final de secuencia, no abstención. Rechazar cero frames válidos no certifica rechazo de un video sin manos.
- Los exports guardan hashes y errores, sin referencias/hipótesis literales. WER se puede auditar a partir de ediciones; faltan estadísticas suficientes para recalcular CER/chrF++ independientemente o revisar hechos, negación, número, referentes, omisiones y alucinaciones.
- BERTScore no fue calculado. No se infieren métricas Top-1/3/5 de una tabla de asociación de pares.
- La fuente fijada, la selección por CAL y el TEST cerrado evitan ciertos cambios de protocolo; no convierten este DEV histórico en evidencia ciega.
- V6.2 sigue siendo la base estable. No se obtuvo una comparación nueva en cámara ni una mejora semántica que autorice sustituirla.

## 8. Qué justifica T50 y qué no podrá demostrar por sí solo

Las pruebas anteriores muestran que corregir la barrera del prior es insuficiente. Es razonable cambiar a un diagnóstico que aprenda el decodificador desde cero, con un subconjunto FIT pequeño fijado, controles pareados de geometría/relaciones/nuisance y generación libre sin referencias en la entrada.

**T50 FIT64 evalúa capacidad de aprender 64 ejemplos de entrenamiento.** Si un modelo consigue memorizarlos, eso habilita estudiar generalización; no demuestra por sí solo alineación semántica robusta, nuevas personas, datos nuevos ni traducción real. Si no logra aprenderlos, ofrece un diagnóstico de arquitectura, optimización o representación antes de gastar otra ejecución sobre DEV. Sus resultados deben registrarse por separado, con sus propios denominadores, sin elegir modelos mediante estos resultados históricos.

## 9. Integridad de las ramas principales

Consulta de solo lectura a las 03:44:58 UTC del 2026-12-03:

- `GatDeguin/repos_train:main`: `0f28c0ed9c9950a843aba86506b3fa9c7ea7a520`.
- `GatDeguin/SLT_v2:main`: `7be832659f0e9fe8241eb49c83bda5d8c32091e9`.

Ambos heads coinciden con el registro T47. Este cierre no los modificó. La API informa `protected:false`; por ello se describe su **conservación**, sin afirmar una protección de rama configurada en GitHub. No se cambiaron reglas ni dependencias de producción.

