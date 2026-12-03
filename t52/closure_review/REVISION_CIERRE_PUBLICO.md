# Revisión independiente del cierre público T52

**Dictamen: listo para publicar, sin defectos materiales detectados en las versiones identificadas por hash en `RECIBO_REVISION.json`.** Esta revisión no modifica la decisión, no selecciona modelos y no ejecuta un experimento nuevo.

## Cifras y alcance

Los 98 resúmenes de generación publicados —12 redes por ocho condiciones y dos baselines— coinciden con el artefacto recuperado. Los conteos, WER/CER, diversidad, EOS y macro por grabación coinciden también con la auditoría independiente. Las cuatro tablas del informe reproducen correctamente cifras y redondeos. La selección, los 12 rankings, los controles de integridad y los agregados léxicos son coherentes entre JSON público, informe y evidencia privada. `decision.json` coincide con la decisión incluida en ambos documentos.

La conclusión está respaldada: tres comparaciones visuales reducen WER y una empeora; ninguna aumenta las victorias del ranking de fuentes. Los cuatro modelos visuales con contraste mejoran WER al desordenar o invertir. El informe distingue margen NLL, frecuencia de ranking y generación libre; no convierte preferencia condicionada bajo teacher forcing en comprensión. La conservación de un marcador de negación y las omisiones de dígitos se presentan como inventarios léxicos, con sus límites explícitos, sin atribuir alcance de negación ni fidelidad factual frente al video.

La sensibilidad por grabación se describe correctamente como retiro aritmético de un grupo, sin reentrenamiento ni validación cruzada. CAL histórico, selección por CAL y falta de identidades certificadas están explícitos. Las latencias son de generación por lotes sobre clips completos, sin cámara; no se afirma causalidad continua o tiempo real. El informe distingue los cálculos del auditor de chrF++/BLEU y demás mediciones conservadas del productor, y declara que no hubo reinferencia Torch local.

## Contenido público y tamaño

Se recorrieron todos los campos y cadenas del JSON final. Contiene métricas agregadas, identificadores de grabación, hashes, metadatos y explicaciones de alcance. **No se encontraron captions, hipótesis generadas, secuencias de tokens, coordenadas ni claves privadas/credenciales.** Las diferencias numéricas globales entre pesos no son pesos o geometría exportados.

La versión inicial de 741.069 bytes repetía extensamente el cotejo con T51 por grabación y por tensor. El responsable compactó ese detalle y conservó el completo en la auditoría privada. La versión revisada tiene **293.775 bytes**, una reducción de 447.294 bytes (aproximadamente 60,4%). Los resúmenes y hashes del cotejo son un subconjunto fiel de la auditoría; las métricas propias T52 y sus rankings por grabación permanecen íntegros. No queda una redundancia material que justifique retrasar el cierre.

## Procedencia y límites de esta revisión

Se contrastaron exclusivamente los seis archivos enumerados en el recibo, incluida la auditoría completa ya producida. El SHA-256 del estado final es `175f13035d37abf8aed986374cb384069e35101deae0e0df6ef666ea8c3211bb`; el del informe es `1450677adcdb4eee4e45aac1cb095a3162f983309d5e9880b0890b4b535f521f`.

No se volvieron a ejecutar inferencia, entrenamiento, adquisición, tokenización ni métricas lingüísticas sobre texto privado. Las afirmaciones operativas sobre el servicio remoto y la preservación histórica no recibieron una nueva consulta de red en esta revisión: se comprobó la coherencia del cierre con la evidencia disponible. La nota previa de próxima hipótesis quedó intacta.
