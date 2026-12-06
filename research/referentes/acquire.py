"""Build a six-entry reference from a pinned public LSA dictionary; no existing holdouts are read."""
import argparse, concurrent.futures, hashlib, json, urllib.request, urllib.parse
from pathlib import Path
COMMIT='f6baaae16df94e8a58b0efeef378de09ac221ce3'
BASE='https://raw.githubusercontent.com/Avril2304/HandUp/'+COMMIT+'/'
LABELS={'YO':(1,0),'Nosotros':(1,1),'Vos':(2,0),'Ustedes':(2,1),'Él / Ella':(3,0),'Ellos / Ellas':(3,1)}
def get(url):
    with urllib.request.urlopen(url,timeout=45) as s:return s.read()
def build(catalog,tree):
    items=json.loads(catalog)['signs']
    paths={x['path'].lower():x for x in json.loads(tree)['tree'] if x['type']=='blob'}
    rows=[]
    for name,(person,plural) in LABELS.items():
        found=[x for x in items if x['word']==name]
        if len(found)!=1:raise ValueError(name)
        r=found[0];f=paths[('ProyectoFinal/'+r['media']['video']).lower()]
        rows.append(dict(id=r['id'],label=name,person=person,plural=plural,source=r['source'],path=f['path'],blob=f['sha'],size=f['size']))
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path);p.add_argument('manifest',type=Path)
    p.add_argument('--catalog',type=Path);p.add_argument('--tree',type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    catalog=a.catalog.read_bytes() if a.catalog else get(BASE+'ProyectoFinal/signs_database.json')
    tree=a.tree.read_bytes() if a.tree else get('https://api.github.com/repos/Avril2304/HandUp/git/trees/'+COMMIT+'?recursive=1')
    rows=build(catalog,tree)
    def dl(r):
        b=get(BASE+urllib.parse.quote(r['path']));assert len(b)==r['size'] and hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==r['blob']
        (a.out/(r['id']+'.mp4')).write_bytes(b);r['sha256']=hashlib.sha256(b).hexdigest()
    with concurrent.futures.ThreadPoolExecutor(6) as ex:list(ex.map(dl,rows))
    a.manifest.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
