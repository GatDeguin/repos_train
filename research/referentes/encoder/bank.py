import argparse,collections,hashlib,json,unicodedata,zipfile
from pathlib import Path
p=argparse.ArgumentParser()
for k in ('cedeti','handup','tree','previous','output'):p.add_argument(k,type=Path)
a=p.parse_args()
def norm(s):return unicodedata.normalize('NFC',s.strip().casefold())
old={norm(r['label']) for r in json.loads(a.previous.read_text())}|{'nene','nenes','bicicleta'}
with zipfile.ZipFile(a.cedeti) as z: A={norm(n.split('/')[-2]):n for n in z.namelist() if n.endswith('/sign.avi')}
tree=json.loads(a.tree.read_text());names={o['path'].casefold():o for o in tree['tree'] if o['type']=='blob'}
rows=[]
for r in json.loads(a.handup.read_text())['signs']:
    name=norm(r['word'])
    if r['source'] not in ('señario_v1','señario_v2') or name in old or len(name)<2 or name not in A or r['category'] in ('numeros','abecedario'):continue
    item=names.get(('ProyectoFinal/'+str(r['media']['video'])).casefold())
    if item:rows.append(dict(id=r['id'],label=name,A=A[name],B=item['path'],B_oid=item['sha'],source=r['source'],commit=tree['sha']))
freq=collections.Counter(x['label'] for x in rows);rows=[x for x in rows if freq[x['label']]==1]
rows.sort(key=lambda r:hashlib.sha256(('sli-lex-transfer-v1/'+r['label']).encode()).hexdigest())
a.output.write_text(json.dumps(rows[:12],ensure_ascii=False,indent=2)+'\n')
print('eligible',len(rows),'bank',len(rows[:12]))
