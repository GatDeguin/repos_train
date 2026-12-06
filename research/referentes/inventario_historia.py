"""Check local historical deliverables; publish only archive-level digests and counts."""
import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("carpeta", type=Path)
parser.add_argument("salida", type=Path)
args = parser.parse_args()
selected = []
for path in sorted(args.carpeta.glob("*.zip")):
    match = re.search(r"_T(\d+)_", path.name)
    if match and 81 <= int(match.group(1)) <= 99 and "privad" not in path.name:
        selected.append(path)
selected.extend(sorted((args.carpeta / "anteriores").glob("*.zip")))
records = []
for path in selected:
    with zipfile.ZipFile(path) as archive:
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"Error CRC en {path.name}")
        files = sum(not entry.is_dir() for entry in archive.infolist())
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    records.append(dict(archivo=path.name, sha256=digest, bytes=path.stat().st_size, miembros_archivo=files))
args.salida.write_text(json.dumps(records, indent=2, ensure_ascii=False)+"\n")
print(f"{len(records)} ZIP verificados")
