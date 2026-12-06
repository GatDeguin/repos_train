"""Download only the pinned public author files for research use."""
import argparse,hashlib,json,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args()
source=json.loads(Path(__file__).with_name('model.json').read_text())
a.out.mkdir(parents=True,exist_ok=True)
for name,sha in source['digest'].items():
    out=a.out/name
    if out.is_file() and hashlib.sha256(out.read_bytes()).hexdigest()==sha:continue
    url=f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/{name}"
    with urllib.request.urlopen(url,timeout=90) as f:body=f.read()
    if hashlib.sha256(body).hexdigest()!=sha:raise ValueError(name)
    out.write_bytes(body)
