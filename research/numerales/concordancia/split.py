"""Prospective weak-label split using Spanish determiner agreement in catalog TRAIN only."""
import argparse
import collections
import csv
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

def h(text):
    return hashlib.sha256(text.encode()).hexdigest()

def normalized_word(s):
    return ''.join(c for c in unicodedata.normalize('NFD',s) if not unicodedata.combining(c))

def build(annotations,history):
    sys.path.insert(0,str(history))
    from replay import select
    with annotations.open() as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='train']
    _,past,_=select(rows)
    excluded={r['video_ref'] for r in past}
    excluded.add('noticias-en-lengua-de-senas-argentina-resumen-semanal-28032021')
    bins={'fit':[], 'development':[], 'reserve':[]}
    articles={'el':0,'la':0,'un':0,'una':0,'los':1,'las':1,'unos':1,'unas':1}
    for r in rows:
        if r['video_ref'] in excluded:continue
        words=re.findall(r'[^\W\d_]+', r['text'].lower(),re.UNICODE)
        marks=[(i,articles[w]) for i,w in enumerate(words) if w in articles]
        if len(marks)!=1:continue
        i,y=marks[0]
        if i+1==len(words):continue
        word=normalized_word(words[i+1])
        if len(word)<3:continue
        g=h('concordancia-v1/'+r['video_ref'])
        partition=int(g[:8],16)%10
        dest='fit' if partition<6 else 'development' if partition<9 else 'reserve'
        bins[dest].append(dict(id=r['id'],group=r['video_ref'],word=word,y=y,pose=r['pose_file']))
    def pairs(lst):
        singular={r['word'] for r in lst if r['y']==0}
        bucket=collections.defaultdict(lambda:[[],[]])
        for r in lst:
            if r['y']==0:lemma=r['word']
            else:
                w=r['word']
                stems=set(([w[:-1]] if w.endswith('s') else [])+([w[:-2]] if w.endswith('es') else [])+([w[:-3]+'z'] if w.endswith('ces') else []))
                shared=stems&singular
                if len(shared)!=1:continue
                lemma=shared.pop()
            bucket[lemma][r['y']].append(r)
        out=[]
        for lemma,(a,b) in sorted(bucket.items()):
            if not a or not b:continue
            for x,y in zip(sorted(a,key=lambda r:h(r['id'])),sorted(b,key=lambda r:h(r['id']))):
                out.append(dict(lemma=lemma,sg=x,pl=y))
        return sorted(out,key=lambda d:h(d['sg']['id']+d['pl']['id']))
    return {k:pairs(v) for k,v in bins.items()},excluded

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('annotations','historic_scripts','private_manifest','public_record'):p.add_argument(k,type=Path)
    a=p.parse_args()
    banks,exc=build(a.annotations,a.historic_scripts)
    report={}
    for k,rows in banks.items():
        report[k]=dict(n_pairs=len(rows),recordings=len({r[t]['group'] for r in rows for t in ['sg','pl']}),lemmas=len({r['lemma'] for r in rows}),manifest_sha256=h(json.dumps(rows,sort_keys=True,ensure_ascii=False)))
    report['excluded_historical_recordings']=len(exc)
    a.private_manifest.write_text(json.dumps(banks,ensure_ascii=False))
    a.public_record.write_text(json.dumps(report,indent=2)+'\n');print(report)
