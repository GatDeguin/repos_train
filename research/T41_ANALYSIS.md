# T41 — Auditoría y análisis sin reentrenamiento

Los scripts de esta nota se preparan y revisan antes de inspeccionar resultados DEV de T41. No adquieren poses ni ejecutan inferencia. Son independientes del runner de entrenamiento y requieren únicamente Python, NumPy y la biblioteca estándar.

## Auditoría de cada artefacto

```bash
python3 tools/verify_t41_artifact.py \
  --audit /ruta/audit_t41 \
  --parent-zip /ruta/t34-continuous-audit.zip \
  --out /ruta/verificacion_t41.json
```

Comprueba manifiesto y hashes, parentesco con T34, cobertura, identidad de las fuentes, vocabulario, agendas, estructura de pesos, prior, elección del mínimo CAL registrado y aritmética de los reportes. Los JSON de verificación se guardan fuera de los directorios auditados.

La auditoría no vuelve a obtener logits de los pesos ni puede recalcular pérdidas CAL sin sus predicciones. Tampoco establece correspondencia lingüística entre palabras, señas o hechos. Esos límites se incluyen en su salida.

## Integración de las semillas

```bash
python3 tools/summarize_t41_results.py \
  --audit /ruta/primeras_dos_semillas \
  --verification /ruta/verificacion_dos.json \
  --audit /ruta/tercera_semilla \
  --verification /ruta/verificacion_tres.json \
  --out /ruta/T41_RESULTADOS_AGREGADOS.json
```

Se exige que cada verificación esté aprobada y ligada al manifiesto actual; además deben coincidir los datos realmente usados, referencias, prior, pares auxiliares y ajustes científicos. Se rechazan semillas duplicadas o cohortes distintas. El diff de los commits productores debe confirmar por separado que sólo cambió el transporte entre ejecuciones.

El análisis alinea los 119 pares por IDs, publica cada semilla y control, y distingue tasas micro de tasas macro. Para la incertidumbre descriptiva promedia las diferencias de las semillas dentro de cada grabación y remuestrea las siete grabaciones. El intervalo bootstrap de 20.000 réplicas corresponde a la diferencia macro, no a la micro. Las 128 inversiones de signo también son descriptivas: no se presentan como una prueba confirmatoria ni se establece un umbral de promoción.

Los aciertos top-5 tienen 1.190 posiciones por semilla; no son frases traducidas. El vocabulario restringido procede de un filtro de frecuencia y soporte en FIT, sin certificar contenido semántico. Los mismos paneles DEV se usaron en trabajos anteriores.

## Verificación del código de análisis

El verificador fue contrastado contra los reportes históricos de T34 y contra alteraciones deliberadas de aciertos, decisiones y referencias. El resumidor incluye seis fixtures sintéticos: alineación, manipulación de conteos, identidad incompatible, semillas opuestas y bloques/signos. No se cuentan como evidencia natural de LSA.

```bash
python3 tools/summarize_t41_results.py --self-test
```
