# T45 — Aprendizaje con prefijos LSA64 / auditoría T42

Estado: investigación local realizada; sin promoción y sin afirmar traducción robusta.

T44: 18 artefactos privados recuperados anteriormente, 2.944/3.200 RGB. T45 usa exclusivamente 1.792 clips de TRAIN: FIT señantes 1–4 (1.152), CAL señante 5 (320), evaluación interna señante 6 (320). Son identidades históricas; no es una reserva independiente del proyecto. No se extraen ni evalúan coordenadas de DEV/TEST histórico. Modelo estable y candidato RGB no recuperados en esta ejecución, sin modificaciones de producción.

Representación T44 relacional de 5.047 características, Ridge alpha=100; candidato ajustado con 25/50/75/100% del prefijo observado (pesos .5/.5/.5/1), mismo escalador FIT. Criterio prefijado CAL: mejora media temprana >=2 pp y regresión completa <=1 pp. CAL: +30.9375 pp temprano, +3.4375 pp completo; se congela candidato.

| Fracción observada | Refit T44 /320 | T45 /320 |
|---|---:|---:|
| 25% | 125 | 226 |
| 50% | 120 | 241 |
| 75% | 250 | 293 |
| 100% | 290 | 301 |

Clip completo: Top3 304→312; Top5 309→313; macro-F1 0.893607→0.929516; cobertura 313/320 ambos, aciertos admitidos 284→295. 15 corregidos, 4 regresiones. Control sin geometría entrenado 39/320; estático 131→136, invertido 102→112, desordenado 145→188, desorden preservando máscara 244→255; geometría cero 5/320 ambos; blanco 5/320 bruto, 0/320 emitidos. No prueba de semántica ni de límites. Se aumentaron ejemplos/peso total; no se aisló el efecto de regularización. Inferencia individual CPU mediana 0.771 ms, p95 0.969 ms con clip completo, sin extracción/cámara.

Replay local de 10.240 predicciones originales, 447 verificaciones métricas; 4 pesos verificados en ambas particiones. Evidencia privada: SLT_LSA_T45_prefijos_auditoria_T42.zip, SHA256 d5cde4b7263056598ddd419b939c82482871b2ba5b354eda8ab3827e604dbc45, 2.175.419 bytes, 19 archivos con hashes y manifiesto. Código ejecutado, pesos, recibos, resultados, predicciones y verificador están en el paquete de conversación; no se redistribuyen coordenadas o subtítulos aquí.

T42 recuperado (no nuevo entrenamiento T45): https://github.com/GatDeguin/repos_train/actions/runs/47009060797 ; artifact 15675570594 ; SHA256 4e88be99f781153d0de8f6fab40ffbd588d94769b1c22941b93f6f73d961bfd2. Cuatro modelos, 1.023 FIT/144 CAL/238 DEV histórico. 13 hashes internos verificados, 1.071 matrices y 1.904 filas de generación recontadas. Visual greedy 3604/3627 errores WER, 2 salidas distintas (202/36); visual beam3 y controles 3623/3627 errores, misma salida en 238/238, BLEU4 reportado 0. Bruto visual strict 0/119; residual visual−cero 14/119. No traducción exacta. Sin textos literales, no se puede recalcular BLEU, chrF++, CER, BERTScore ni hechos.

Siguiente intervención: entrenar contribución visual residual con contrastes por grabación (mismo objetivo textual, videos compatibles/incompatibles) y prior congelado. Comparar CE, residual y control sin geometría con presupuesto idéntico; CAL antes de una reserva admisible. Sin nueva ejecución externa iniciada en T45.