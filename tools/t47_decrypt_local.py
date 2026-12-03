"""Decrypt one completed T47 log envelope locally; never run this in public CI."""
import argparse
import hashlib
import io
import json
import os
import pathlib
import tempfile
import zipfile

from t47_private_envelope import parse_log, unpack


def verify_zip(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        if len(names) != len(set(names)) or any(pathlib.PurePosixPath(n).name != n for n in names):
            raise ValueError("duplicate or nonlocal ZIP entry")
        if z.testzip() is not None:
            raise ValueError("ZIP CRC failure")
        if sum(p.file_size for p in z.infolist()) > 16_000_000:
            raise ValueError("expanded ZIP exceeds recovery bound")
        sums = json.loads(z.read("SHA256SUMS.json"))
        if set(names) != set(sums) | {"SHA256SUMS.json"}:
            raise ValueError("ZIP contents differ from hash manifest")
        for name, expected in sums.items():
            if hashlib.sha256(z.read(name)).hexdigest() != expected:
                raise ValueError("inner file checksum mismatch")
        manifest = json.loads(z.read("manifest.json"))
        ids = {f"{c:03d}_{s:03d}_001" for c in range(1, 65) for s in (1, 4, 7, 8)}
        if set(manifest["requested"]) != ids or set(manifest["rows"]) != ids:
            raise ValueError("recovery denominator is not the historical256")
        admitted = {i for i, row in manifest["rows"].items() if "error" not in row}
        if set(n[:-4] for n in names if n.endswith(".npz")) != admitted:
            raise ValueError("NPZ set differs from admitted IDs")
        if len(admitted) != manifest["coverage"]:
            raise ValueError("coverage differs from admitted NPZ count")
        return {"files_verified": len(sums), "requested": 256, "admitted": len(admitted),
                "test_samples": 0, "historical_exposure": True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=pathlib.Path, required=True)
    p.add_argument("--private-key", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    args = p.parse_args()
    meta, chunks = parse_log(args.log.read_text(encoding="utf-8"))
    data = unpack(meta, chunks, args.private_key.read_bytes())
    receipt = verify_zip(data)
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        if out.read_bytes() != data:
            raise ValueError("refusing to overwrite a different existing private archive")
    else:
        fd, tmp = tempfile.mkstemp(prefix=".t47-", dir=out.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
            os.chmod(tmp, 0o600)
            os.replace(tmp, out)
        finally:
            if pathlib.Path(tmp).exists():
                pathlib.Path(tmp).unlink()
    receipt.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), path=str(out),
                   ciphertext_sha256=meta["ciphertext_sha256"])
    out.with_suffix(out.suffix+".receipt.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
