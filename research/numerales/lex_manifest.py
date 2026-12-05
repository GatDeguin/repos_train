"""Construct a prospective concept split from the two versioned Teaching collections."""
import argparse
import collections
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import unicodedata
import urllib.parse
import urllib.request
import zipfile

def normalized(s):
    return unicodedata.normalize('NFC',s.strip().casefold())

def fetch(row,root,archive):
    for side in ('A','B'):
        dest=root / row['split'] / side / (row['id']+('.avi' if side=='A' else '.mp4'))
        dest.parent.mkdir(exist_ok=True,parents=True)
        for attempt in range(3):
            try:
                if dest.exists():
                    body=dest.read_bytes()
                elif side=='A':
                    with zipfile.ZipFile(archive) as zipf:
                        body=zipf.read(row['A'])
                else:
                    u='https://raw.githubusercontent.com/Avril2304/HandUp/'+row['commit']+'/'+urllib.parse.quote(row['B'])
                    with urllib.request.urlopen(u,timeout=40) as resp:
                        body=resp.read()
                if side=='B':
                    oid=hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()
                    if oid!=row['oid']:
                        raise ValueError('Incorrect Git object')
                dest.write_bytes(body)
                break
            except OSError:
                if attempt==2: raise
                time.sleep(1+attempt)

def main():
    p=argparse.ArgumentParser()
    for arg in ('archive','catalog','tree','output','cache'): p.add_argument(arg,type=Path)
    p.add_argument('--fetch',choices=('alignment','development','reserved'),nargs='*',default=[])
    a=p.parse_args()
    with zipfile.ZipFile(a.archive) as z:
        ma=collections.defaultdict(list)
        for name in z.namelist():
            if name.endswith('/sign.avi'): ma[normalized(name.split('/')[-2])].append(name)
    tree=json.loads(a.tree.read_text()); mb={i['path'].casefold():i for i in tree['tree'] if i['type']=='blob'}
    items=[]
    for r in json.loads(a.catalog.read_text())['signs']:
        label=normalized(r['word'])
        if r['source']!='LSA Database' or r['category'] in ('abecedario','numeros') or len(ma[label])!=1 or len(label)<2:continue
        video=r['media']['video']
        path=mb.get(('ProyectoFinal/'+str(video)).casefold())
        if path:
            items.append(dict(id=r['id'],label=label,A=ma[label][0],B=path['path'],commit=tree['sha'],oid=path['sha']))
    counts=collections.Counter(i['label'] for i in items)
    items=[r for r in items if counts[r['label']]==1]
    items.sort(key=lambda i:hashlib.sha256(('SLT-cross-lex-1/'+i['label']).encode()).hexdigest())
    for n,r in enumerate(items):
        r['split']='alignment' if n<20 else 'development' if n<36 else 'reserved'
    data=json.dumps(items,ensure_ascii=False,indent=2)+'\n'
    if a.output.exists() and a.output.read_text()!=data:
        raise ValueError('Manifest differs')
    a.output.write_text(data)
    print(collections.Counter(r['split'] for r in items),flush=True)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda r:fetch(r,a.cache,a.archive),[r for r in items if r['split'] in a.fetch]))

if __name__=='__main__':main()
