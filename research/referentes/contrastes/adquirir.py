"""Descarga únicamente el conjunto explicitado y verifica el objeto Git por contenido."""
import argparse,concurrent.futures,hashlib,json,unicodedata,urllib.parse,urllib.request
from pathlib import Path
REPOS={'HandUp':('Avril2304/HandUp','f6baaae16df94e8a58b0efeef378de09ac221ce3'),'Cuaderno':('SantiagoLAguirre/lsa_dicc','22b3ef97aaa4a93ac6a0b5b4aae8043983989ed2'),'Conecta':('dariostone31-pixel/conectaLSA','ad99187b377439cfa22261446b7a833a5df7b9a3')}
LABELS={'HandUp':['Día','TARDE','Noche'],'Cuaderno':['Buenos días','Buenas tardes','Buenas noches'],'Conecta':['buen-dia','buenas-tardes','buenas-noches']}
def get(url):
    with urllib.request.urlopen(url,timeout=40) as r:return r.read()
def source_table(name, cache):
    owner,commit=REPOS[name];treefile=cache/(name+'.tree.json')
    if not treefile.exists():treefile.write_bytes(get('https://api.github.com/repos/'+owner+'/git/trees/'+commit+'?recursive=1'))
    entries={e['path'].casefold():e for e in json.loads(treefile.read_text())['tree'] if e['type']=='blob'}
    if name=='Conecta':paths=['media/senas/'+l+'.mp4' for l in LABELS[name]]
    else:
        db='ProyectoFinal/signs_database.json' if name=='HandUp' else 'data/diccionario.json'
        j=cache/(name+'.catalog.json')
        if not j.exists():j.write_bytes(get('https://raw.githubusercontent.com/'+owner+'/'+commit+'/'+db))
        tab=json.loads(j.read_text())['signs'];paths=[]
        for label in LABELS[name]:
            word='word' if name=='HandUp' else 'nombre'
            row=next(r for r in tab if r[word]==label)
            paths.append('ProyectoFinal/'+row['media']['video'] if name=='HandUp' else row['media']['url'])
    return [{'source':name,'label':i,'source_label':LABELS[name][i],'commit':commit,'url':'https://raw.githubusercontent.com/'+owner+'/'+commit+'/'+urllib.parse.quote(entries[path.casefold()]['path']),'oid':entries[path.casefold()]['sha']} for i,path in enumerate(paths)]
def acquire(r,out):
    url=r['url']; path=out/(str(r['label'])+Path(url).suffix)
    data=path.read_bytes() if path.exists() else get(url)
    assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==r['oid']
    path.write_bytes(data);return dict(**r,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data))
def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('sources',nargs='+',choices=REPOS);a=p.parse_args()
    a.root.mkdir(exist_ok=True,parents=True)
    for name in a.sources:
        out=a.root/name;out.mkdir(exist_ok=True);rows=source_table(name,a.root)
        with concurrent.futures.ThreadPoolExecutor(3) as pool:
            rec=list(pool.map(lambda r:acquire(r,out),rows))
        (out/'source.json').write_text(json.dumps(rec,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':main()
