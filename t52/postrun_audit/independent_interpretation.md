# T52: interpretación independiente del productor

## Decisión

**No se alcanzó mejora semántica robusta y no corresponde promover ningún modelo.** Hubo una reducción medida de WER para relaciones en ambas semillas, pero el objetivo contrastivo no aumentó la frecuencia de ranking correcto y sus salidas siguen siendo deficientes en generación libre. No se seleccionó una semilla después de abrir los resultados ni se abrió TEST.

## Qué mejora y qué no

Relaciones reduce 596 y 205 ediciones sobre las mismas 2.049 palabras: −29,087 y −10,005 puntos de WER. El signo de estas reducciones se conserva al excluir cualquier grabación de las seis. Sin embargo, hay regresiones en dos grabaciones de cada semilla; el WER resultante es 148,37% y 112,93%, sin una oración completa exacta en ninguno de esos dos modelos. Las salidas se acortan de 2.613 a 2.016 palabras y de 1.451 a 1.118. Esa asociación observada limita una lectura de WER como fidelidad de contenido; no identifica por sí sola un mecanismo causal.

Coordenadas mejora una semilla y empeora la otra: −281 y +612 ediciones. En 511204 empeora cinco de las seis grabaciones y la regresión persiste al quitar cualquiera de ellas. El único exacto de 511203 con contraste es el mismo caso histórico de cuatro palabras/24 caracteres; no aparece ningún exacto nuevo en original.

El contraste eleva el margen medio de NLL negativo−positivo, pero las victorias cambian 81→76 y 82→82 para relaciones, y 86→81 y 90→83 para coordenadas. Confundir margen con acierto habría comunicado una mejora inexistente de discriminación. Además, la NLL original seleccionada empeora en los cuatro modelos visuales. Este ranking recibe el target verdadero bajo teacher forcing y no evalúa traducción libre.

## Controles e integridad

Desordenar, invertir o desordenar coordenadas conservando máscaras mejora WER en varios modelos contrastivos. Por ejemplo, relaciones 511203 baja de 148,37% original a 124,26% desordenado; relaciones 511204 baja de 112,93% a 106,98% con máscara fija. Coordenadas 511204 obtiene 100,98% estático frente a 127,57% original, y consigue su único exacto únicamente en estático. Esto impide atribuir las menores distancias textuales a una lectura temporal fiel de LSA.

La repetición CE es fuerte como referencia experimental: seis archivos de pesos idénticos a T51 y 6.912 predicciones de condiciones idénticas; los dos T42 también repiten sus salidas. Nuisance tiene igualdad positiva/negativa y 144 empates en cada ranking, score 0,5. Sus pesos CE/contraste no son idénticos: L2≈0,03157/0,01284 y máximos absolutos≈0,00403/0,00457. El smoke había medido un gradiente pequeño pero no cero, 5,4744e−8. Los originales nuisance siguen idénticos; cambia una sola salida blank en 511203, con una edición adicional, y ese input se abstiene antes del decoder en el gate. No se atribuye automáticamente toda divergencia a redondeo.

## Semántica y alcance

El diagnóstico literal detecta 35/35 menciones numéricas de referencia omitidas en todos los modelos; relaciones contrastivas 511203 conserva un marcador de negación y omite 15/16, frente a 16/16 en los demás. También inserta 23 marcadores nuevos y 140 menciones con dígitos; no es evidencia de una mejora factual. Las reglas no reconocen equivalencias con palabras numéricas o paráfrasis y no certifican errores de alcance de negación ni alucinaciones del video.

La siguiente hipótesis útil es verificar cobertura y correspondencia de la evidencia visual y temporal en material FIT predefinido y disjunto, manteniendo los bancos de evaluación cerrados. Estos resultados no justifican barrer pesos del contraste sobre CAL ni abrir TEST. La causa de la generalización deficiente no quedó identificada por T52.

Fuente: `completed_t52_audit.json`, SHA256 `7552bc1fb7df95bd1709c88a1d9b0df13a27c8d1845dc10baa9fb9e56257edf9`; `public_summary.json` contiene los agregados. Esta interpretación no ejecutó otro entrenamiento ni modificó el snapshot previo.
