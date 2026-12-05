# Procedencia de las parejas léxicas abiertas

Se cotejaron 20 parejas de alineación y 16 de desarrollo entre Sueñaletras Argentina y HandUp. Los 72 archivos tienen SHA-256 distintos entre sí. La revisión por comparación de fotogramas al 25, 50 y 75 % distinguió las dos tomas de cada pareja.

En HandUp, 18 clips resultaron byte a byte idénticos a miembros de LSA64 CUT (8 de alineación y 10 de desarrollo), todos del señante 001 y la repetición 001, según la nomenclatura pública del corpus. Otros seis muestran tres vistas simultáneas. Quedaron ocho pares de alineación y cuatro de desarrollo con una sola vista y sin esa coincidencia. La independencia de identidad de las personas sigue sin certificación. La auditoría se limitó a las 36 parejas previamente abiertas. [Descripción y archivos oficiales LSA64](https://facundoq.github.io/datasets/lsa64/) · [Fuentes declaradas por HandUp](https://github.com/Avril2304/HandUp/blob/f6baaae16df94e8a58b0efeef378de09ac221ce3/README.md)

## Reproducción

Desde la carpeta que contiene los dos subdirectorios, con el entorno indicado en `referencias_numericas/README.md`, ejecutar estos comandos con el intérprete experimental. `trabajo-privado` se puede reemplazar por cualquier directorio de trabajo.

```sh
python referencias_numericas/adquirir.py trabajo-privado --lex
python procedencia/audit_lex.py trabajo-privado/lex trabajo-privado/auditoria
python procedencia/match_lsa64.py trabajo-privado/lex trabajo-privado/auditoria raw 1C7k_m2m4n5VzI4lljMoezc-uowDEgIUh matches_raw.json
python procedencia/match_lsa64.py trabajo-privado/lex trabajo-privado/auditoria cut 18VuWBAxHaSBbO7wx57kQVre78FN7GYzQ matches_cut.json
python procedencia/verify_cut_identity.py trabajo-privado/auditoria trabajo-privado/lex
python procedencia/classify_provenance.py trabajo-privado/auditoria
```

La detección preliminar compara longitudes y CRC32 con los índices de los 3.200 miembros MP4 de cada archivo oficial. La comprobación final compara SHA-256 de los 18 candidatos con sus pares de HandUp mediante lecturas parciales del archivo público. Los bytes se comprueban en memoria. El método solo solicita los miembros cuyo nombre corresponde a señante 001 y repetición 001. Cada coincidencia figura en `sha256_cut_matches.json`.

`audit_lex.py` compara secuencias de hashes perceptuales con y sin reflexión horizontal y registra la duración a partir de los fotogramas decodificados. La interpretación de tomas y paneles procede de una revisión visual documentada en `abiertos.json`. El indicador `--private-montage` permite repetir esa revisión en privado con imágenes locales de tres instantes por clip.
