# Reproducir la auditoría T52D desde el checkout y la evidencia

El adaptador no modifica el auditor congelado. Usa únicamente Python3 estándar,
sin red, sin paquetes adicionales y sin abrir corpus, arrays o captions. No se
necesita una carpeta `.git`: se verifican los hashes de los inputs publicados.

Para obtener también los reportes de texto byte idénticos, usar Python sobre un
sistema con newline nativo LF, como Linux o WSL. El auditor original se conserva
sin cambios, incluida su escritura de texto. Los archivos del checkout deben
conservar los bytes originales de Git, sin conversión de LF a CRLF.

## Archivos necesarios

1. Un checkout del productor `ac2b5bd6bcd74d4e75cb393306bd99bd978fb938`, o un
   checkout que conserve exactamente los once inputs públicos verificados.
2. La evidencia privada extraída, con estas rutas:

```text
inputs/job.log
inputs/run_final.json
inputs/job_final.json
inputs/artifact_listing.json
private_inputs/clip_exposure_ledger.json
private_inputs/t50d_receipts.json
```

Los dos `private_inputs` son exclusivamente metadata histórica: el ledger de
exposición y los233 recibos T50D. No contienen arrays, videos ni captions.

El adaptador debe permanecer junto a estos cuatro archivos ya fijados:

```text
audit_completed_logs.py
audit_contract.json
pre_log_verification.json
FROZEN_AUDITOR_SHA256SUMS.json
```

## Comando

Con el ZIP de evidencia extraído y el checkout disponible, ejecutar:

```bash
python3 /ruta/repos_train/t52d/postrun_audit/replay_from_checkout.py \
  --checkout /ruta/repos_train \
  --evidence /ruta/evidencia \
  --out /ruta/replay_t52d
```

La ubicación del adaptador puede variar; sus cuatro archivos compañeros deben
estar en la misma carpeta. `--out` debe ser un directorio nuevo.

El adaptador verifica los hashes de los once inputs públicos, los dos privados,
los cuatro inputs normalizados y el auditor. Copia solo el mapping explícito a
un workspace temporal, ejecuta el auditor original con `--workspace`, `--plan`
y `--input-dir`, y después elimina el workspace.

La ejecución exige que `audit_report.json` tenga exactamente este SHA256:

```text
5b0e2b83fb7523fd38fa2449156254dfd28054f31505afe72a6d7c8b1a1ddfce
```

Los outputs originales mantienen su manifiesto
`AUDIT_OUTPUT_SHA256SUMS.json`. El adaptador agrega un archivo separado,
`checkout_replay_receipt.json`, con mapping, hashes y resultado. Ese recibo
adicional no modifica ni pretende estar incluido en el manifiesto original.

## Prueba efectuada

Se armó localmente un checkout mínimo con los once inputs públicos de los hashes
publicados, más una evidencia con los cuatro inputs normalizados y solo los dos
privados. El auditor reconstruyó el mismo informe SHA256. La prueba no accedió a
red ni reabrió el corpus; verifica reproducibilidad de metadata y reportes, no
las arrays transitorias que el productor ya había descartado.
