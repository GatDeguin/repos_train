"""Replay only the two open GIFs, from recorded public URLs and verified bytes. Does not fetch any reserve."""
import argparse,hashlib,json,subprocess,sys,urllib.request
from pathlib import Path
HERE=Path(__file__).resolve().parent
def run(*args):subprocess.run([sys.executable,*[str(a) for a in args]],check=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scratch',type=Path);p.add_argument('bank_a',type=Path);p.add_argument('bank_b',type=Path);a=p.parse_args()
    root=a.scratch;root.mkdir(exist_ok=True,parents=True); poses=root/'pose'
    sources=json.loads((HERE/'manifiesto.json').read_text());ident=json.loads((HERE/'extraccion_horas.json').read_text())
    for row in sources:
        if row['ref']!='horas':continue
        stem='horas_'+str(row['quantity']);dst=root/(stem+'.gif')
        if not dst.exists():
            with urllib.request.urlopen(row['url'],timeout=45) as response:dst.write_bytes(response.read())
        if hashlib.sha256(dst.read_bytes()).hexdigest()!=ident[stem]['sha256']:raise ValueError(stem)
    run(HERE/'extraer.py',root,poses,root/'extraccion.json','--names','horas_2','horas_3')
    run(HERE/'lector.py',a.bank_a,a.bank_b,poses,root/'result.json','--contexts','horas')
    expected=json.loads((HERE/'horas.json').read_text());actual=json.loads((root/'result.json').read_text())
    for method in ('geometry','DTW','duration_mask'):
        if actual[method]!=expected[method]:raise ValueError('Ranks or controls changed: '+method)
    print('Verificados dos GIF por SHA-256 y todos los rankings y controles; reserva sin consultar.')
