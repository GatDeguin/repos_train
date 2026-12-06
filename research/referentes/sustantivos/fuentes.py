"""Resolve only the four licensed article-photo cells and two publicly distributed HandUp video entries."""
import hashlib,json
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import quote
import fitz
ROOT=Path(__file__).parent
urls={'Q':'https://revele.uncoma.edu.ar/index.php/lingustica/article/download/4724/61702','B':'https://escuela-linguistica-de-buenos-aires.github.io/files/2020-workshop-BoriaMunozPerez.pdf'}
def digest(body):return hashlib.sha256(body).hexdigest()
import argparse
pa=argparse.ArgumentParser();pa.add_argument('private',type=Path);pa.add_argument('manifest',type=Path);pa.add_argument('--moretti',type=Path);pa.add_argument('--boria',type=Path);args=pa.parse_args()
WORK=args.private
WORK.mkdir(parents=True,exist_ok=True)
if args.moretti:
    q=args.moretti.read_bytes()
else:
    try:
        q=urlopen(urls['Q'],timeout=40).read()
        if not q.startswith(b'%PDF'): raise ValueError('not a PDF')
    except (OSError, ValueError):
        urls['Q']='https://zenodo.org/api/records/7956672/files/Q072_Moretti_Dossier_LS.pdf/content'
        q=urlopen(urls['Q'],timeout=40).read()
b=args.boria.read_bytes() if args.boria else urlopen(urls['B'],timeout=40).read()
files={'Q':q,'B':b}
record={'source_pdf':{k:dict(url=urls[k],sha256=digest(data)) for k,data in files.items()},'photos':{},'videos':{}}
# Source objects only: do not access image bytes of other cells.
spec={'persona':('Q',4,12,13),'mes':('Q',6,26,27),'libro':('B',1,12,19),'medico':('B',1,16,21)}
for lemma,(src,page,sg,pl) in spec.items():
    pub=fitz.open(stream=files[src],filetype='pdf')
    for morph,ref in [('sg',sg),('pl',pl)]:
        obj=pub.extract_image(ref)
        target=lemma+'_'+morph+'.'+obj['ext']
        (WORK/target).write_bytes(obj['image'])
        record['photos'][target]=dict(src=src,page=page,object=ref,sha256=digest(obj['image']))
repo='Avril2304/HandUp';commit='f6baaae16df94e8a58b0efeef378de09ac221ce3'
for token in ('mes','meses'):
    path='ProyectoFinal/Assets/signs/tiempo/'+token+'.mp4';url='https://raw.githubusercontent.com/'+repo+'/'+commit+'/'+quote(path)
    raw=urlopen(url,timeout=45).read();target=token+'.mp4';(WORK/target).write_bytes(raw)
    record['videos'][target]=dict(url=url,sha256=digest(raw),bytes=len(raw))
args.manifest.write_text(json.dumps(record,indent=2)+'\n')
