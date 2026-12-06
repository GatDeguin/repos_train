"""Weak personal pronoun labels from TRAIN only. Splits and exclusion are computed by whole recording."""
import argparse,collections,csv,hashlib,json,re,sys
from pathlib import Path
LEX=[('yo',),('nosotros','nosotras'),('vos','tú','usted'),('ustedes',),('él','ella'),('ellos','ellas')]
def H(s):return hashlib.sha256(s.encode()).hexdigest()
def select_rows(annotations,older,historic):
    sys.path.insert(0,str(historic))
    from replay import select
    with annotations.open() as f:rows=[r for r in csv.DictReader(f) if r['split']=='train']
    past=json.loads(older.read_text())
    exclude={r[t]['group'] for label in ['development','reserve'] for r in past[label] for t in ['sg','pl']}
    _,old,_=select(rows)
    exclude.update(r['video_ref'] for r in old)
    exclude.add('noticias-en-lengua-de-senas-argentina-resumen-semanal-28032021')
    bins=collections.defaultdict(list)
    for r in rows:
        if r['video_ref'] in exclude:continue
        text=set(re.findall(r'[^\W\d_]+',r['text'].lower(),re.UNICODE))
        cls=[j for j,tokens in enumerate(LEX) if set(tokens)&text]
        if len(cls)!=1 or not 1.2<=float(r['end'])-float(r['start'])<=16:continue
        g=r['video_ref'];n=int(H('pronombre-lsa1-'+g)[:8],16)%10
        section='fit' if n<6 else 'dev' if n<9 else 'reservado'
        bins[section,cls[0]].append(dict(id=r['id'],pose=r['pose_file'],group=g,y=cls[0]))
    out={};report={}
    for section in ('fit','dev','reservado'):
        chosen=[]
        for y in range(6):
            candidates=sorted(bins[section,y],key=lambda r:H('fila/pronombre/'+r['id']))
            chosen.extend(candidates[:min(len(candidates),24)])
        out[section]=chosen
        report[section]=dict(n=len(chosen),groups=len({r['group'] for r in chosen}),class_counts=dict(collections.Counter(r['y'] for r in chosen)),manifest_sha256=H(json.dumps(chosen,sort_keys=True,ensure_ascii=False)))
    assert not any({r['group'] for r in out[x]} & {r['group'] for r in out[y]} for x,y in [('fit','dev'),('fit','reservado'),('dev','reservado')])
    report['previous_recordings_excluded']=len(exclude)
    return out,report
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('annotations','earlier_manifest','history','private','public'):p.add_argument(k,type=Path)
    a=p.parse_args();out,report=select_rows(a.annotations,a.earlier_manifest,a.history);a.private.write_text(json.dumps(out));a.public.write_text(json.dumps(report,indent=2)+'\n');print(report)
