"""Read archived public HTML and use the image sources labelled by the university. No guesses from page slugs."""
import argparse,gzip,hashlib,json,re,urllib.request
from html.parser import HTMLParser
from pathlib import Path

ARCHIVES={'v-1':'https://web.archive.org/web/20250803123021id_/https://www.diccionariodigitallsa.com/v-1','v-3':'https://web.archive.org/web/20250914232033id_/https://www.diccionariodigitallsa.com/v-3'}
# Only entries with an independently published label AND a media URL in these snapshots.
LABELS={'DOS HORAS.gif':('horas',2),'TRES HORAS.gif':('horas',3),'NOSOTROS-DOS.gif':('nosotros',2),'NOSOTROS TRES.gif':('nosotros',3),'ELLOS -DOS.gif':('ellos',2),'ELLOS-3.gif':('ellos',3),'NUM DOS.gif':('aislado',2),'NUM TRES.gif':('aislado',3)}
class Photos(HTMLParser):
    def __init__(self):super().__init__();self.entries=[]
    def handle_starttag(self,tag,attrs):
        if tag!='img':return
        a=dict(attrs);label=a.get('alt','');url=a.get('src','')
        if label in LABELS and url.startswith('https://static.wixstatic.com/media/'):
            self.entries.append((label,url.split('/v1/')[0]))
def read(url):
    with urllib.request.urlopen(url,timeout=45) as resp:raw=resp.read()
    return gzip.decompress(raw) if raw[:2]==b'\x1f\x8b' else raw
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('manifest',type=Path);p.add_argument('media',type=Path)
    p.add_argument('--local-html',type=Path)
    p.add_argument('--phase',choices=['metadata','development','confirmation','standalone'],default='metadata')
    a=p.parse_args();a.media.mkdir(exist_ok=True,parents=True)
    rows=[]
    for group,u in ARCHIVES.items():
        raw=(a.local_html/(group+'.html')).read_bytes() if a.local_html else read(u)
        parser=Photos();parser.feed(raw.decode('utf8'))
        for label,url in parser.entries:
            ref,n=LABELS[label]; rows.append(dict(ref=ref,quantity=n,source_label=label,url=url,archive=u,html_sha256=hashlib.sha256(raw).hexdigest()))
    assert len({r['url'] for r in rows})==len(LABELS)
    rows.sort(key=lambda r:(r['ref'],r['quantity']))
    a.manifest.write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
    targets={'metadata':[],'development':['horas'],'confirmation':['nosotros','ellos'],'standalone':['aislado']}[a.phase]
    for r in rows:
        if r['ref'] not in targets:continue
        dest=a.media/f"{r['ref']}_{r['quantity']}.gif"
        if not dest.exists():dest.write_bytes(read(r['url']))
        print(r['ref'],r['quantity'],hashlib.sha256(dest.read_bytes()).hexdigest())
