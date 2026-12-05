"""Download public assets into a private working directory using pinned SHA-256 hashes."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent

def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()

def save_checked(destination, expected_hash, writer):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and sha(destination) == expected_hash:
        return
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            writer(tmp)
            tmp.flush()
            if sha(name) != expected_hash:
                raise ValueError(f'Checksum mismatch: {destination.name}')
        except BaseException:
            tmp.close()
            name.unlink(missing_ok=True)
            raise
    os.replace(name, destination)

def fetch(url, destination, digest):
    def write(stream):
        with urllib.request.urlopen(url, timeout=90) as resp:
            shutil.copyfileobj(resp, stream)
    save_checked(destination, digest, write)

def extract(archive, member, destination, digest):
    def write(stream):
        with zipfile.ZipFile(archive) as bundle, bundle.open(member) as src:
            shutil.copyfileobj(src, stream)
    save_checked(destination, digest, write)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('work', type=Path)
    p.add_argument('--archive', type=Path, help='Copy already obtained from CEDETi, verified before use')
    p.add_argument('--lex', action='store_true', help='Also acquire only the 36 opened lexical pairs')
    args = p.parse_args()
    config = json.loads((HERE/'fuentes.json').read_text())
    release = config['sources']['A']
    archive = args.archive or (args.work/'cache'/'suena_ar.zip')
    if args.archive:
        if sha(archive) != release['archive_sha256']:
            raise ValueError('Unexpected CEDETi archive')
    else:
        fetch(release['download'], archive, release['archive_sha256'])
    requests = []
    for row in config['numeric']:
        name = f"{row['value']:02d}"
        extract(archive, row['member_A'], args.work/'fit'/(name+'.avi'), row['A_sha256'])
        requests.append((row['B_url'],args.work/'val'/(name+'.mp4'),row['B_sha256']))
    if args.lex:
        rows = json.loads((HERE.parent/'procedencia'/'abiertos.json').read_text())
        if len(rows)!=36 or {r['split'] for r in rows}!={'alignment','development'}:
            raise ValueError('Unexpected lexical subset')
        for r in rows:
            base = args.work/'lex'/r['split']
            extract(archive,r['A'],base/'A'/(r['id']+'.avi'),r['A_sha256'])
            url='https://raw.githubusercontent.com/Avril2304/HandUp/'+r['commit']+'/'+urllib.parse.quote(r['B'])
            requests.append((url,base/'B'/(r['id']+'.mp4'),r['B_sha256']))
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(lambda work: fetch(*work), requests))
    print(f'Verified 20 numeral files; {72 if args.lex else 0} lexical files.')
if __name__=='__main__':
    main()
