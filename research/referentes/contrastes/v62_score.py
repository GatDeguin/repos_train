"""Apply archived V6.2 and best RGB candidate to one of the pre-opened development sources."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib,json,time,resource,sys
import numpy as np
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main(a):
 base=a.archives/'LSA64_V6_2';study=a.archives/'lsa_v63_study'
 sys.path[:0]=[str(base.resolve()),str(study.resolve())]
 import torch,safetensors,run as exp
 from adapted import AdaptedRecognizer
 from core import SPANISH
 from features import blocks,sample
 from portable import Candidate
 sel=json.loads((study/'selection.json').read_text());w=sel['selected']['baseline_weight']
 assert h(study/'candidate.npz')==sel['candidate_sha256'] and w==.25
 stable=AdaptedRecognizer();can=Candidate(study/'candidate.npz');labels={s.casefold():i+1 for i,s in enumerate(SPANISH)}
 dev=[r for r in json.loads(a.manifest.read_text()) if r['split']=='development']
 n=len(dev);data={}
 for r in dev:
  f=a.poses/(r['id']+'.npz')
  if f.exists():
   with np.load(f) as f:data[r['id']]=(f['xy'],f['mask'])
 g={};t0=time.perf_counter()
 for cond in ('original','blank','zero','static','reverse','shuffle','wrong_clip'):
  rng=np.random.default_rng(1918);rows=[]
  for j,r in enumerate(dev):
   k=r['id']
   if k not in data:continue
   donor=(j^1 if a.source_role=='polaridad' else (j+3)%n if a.source_role=='saludo' else (j+1)%n)
   original=dev[donor]['id'] if cond=='wrong_clip' else k
   if original not in data:continue
   x,m=data[original];ix=(np.full(len(x),len(x)//2) if cond=='static' else np.arange(len(x))[::-1] if cond=='reverse' else rng.permutation(len(x)) if cond=='shuffle' else np.arange(len(x)))
   xx=x[ix].copy();mm=m[ix].copy()
   if cond in ('blank','zero'):xx[:]=0
   if cond=='blank':mm[:]=False
   rows.append((k,xx,mm,{}))
  tic=time.perf_counter()
  anyblocks=any(blocks(*sample(x,m))[0] is not None for _,x,m,_ in rows)
  if anyblocks:
   fs,v,*_=exp.feats(rows);base_scores,bv=exp.baseline(rows,fs,v,stable)
   cs,cv=exp.mix(exp.normalize(can.score_blocks(fs)),v,base_scores,bv,w)
  else:
   base_scores=np.zeros((len(rows),64));bv=np.zeros(len(rows),bool)
   for i,(_,x,m,_) in enumerate(rows):
    try: raw,_=stable.prepare(x[:,exp.PRESET],m[:,exp.PRESET])
    except ValueError:continue
    base_scores[i]=exp.normalize(stable.logits(raw)[None])[0];bv[i]=True
   cs=base_scores;cv=bv.copy()
  elapsed=time.perf_counter()-tic
  pred={'stable':{},'best_RGB':{}}
  for i,(k,x,m,_) in enumerate(rows):
   for name,scores,admit in [('stable',base_scores,bv),('best_RGB',cs,cv)]:
    pred[name][k]=(np.argsort(-scores[i],kind='stable')[:5].astype(int)+1).tolist() if admit[i] else []
   if cond=='original':
    try:actual=[p['class_id'] for p in stable.predict(x,m)['top5']]
    except ValueError:actual=[]
    assert pred['stable'][k]==actual,(k,pred['stable'][k],actual)
  g[cond]={}
  for model,outs in pred.items():
   d={}
   for group,items in [('compatible',[r for r in dev if r['label'] in labels]),('out_of_vocabulary',[r for r in dev if r['label'] not in labels]),('all',dev)]:
    plist=[outs.get(r['id'],[]) for r in items];y=[labels.get(r['label']) for r in items]
    ks=[sum(z in p[:k] for z,p in zip(y,plist)) for k in (1,3,5)]
    count=len(y);covered=sum(bool(p) for p in plist)
    f1=[]
    for z in y:
     if z is None: f1.append(0.);continue
     tp=sum(int(v==z and bool(p) and p[0]==z) for v,p in zip(y,plist));den=y.count(z)+sum(bool(p) and p[0]==z for p in plist)
     f1.append(2*tp/den if den else 0.)
    d[group]={'n':count,'top1':ks[0],'top3':ks[1],'top5':ks[2],'correct_top1_vs_emitted':ks[0]/covered if covered else None,'emitted':covered,'abstentions':count-covered,'coverage':(covered/count if count else None),'macro_f1_over_reference_labels':(float(np.mean(f1)) if f1 else None)}
   d['per_label']={r['label']:{'expected':labels.get(r['label']),'top5':outs.get(r['id'],[])} for r in dev};g[cond][model]=d
  g[cond]['combined_batch_seconds_two_models_after_extraction']=elapsed
 output=dict(source_role=a.source_role,interface='V6.2 camera.video at 15 Hz; fewer than 12 frames abstain; original V6.2 top5 independently checked against per-clip predict; candidate selected with frozen 25% baseline and fallback as archived',version={'torch':torch.__version__,'safetensors':safetensors.__version__,'numpy':np.__version__},source_manifest_sha256=h(a.manifest),candidate_selection_sha256=h(study/'selection.json'),archives={p.name:h(p) for p in a.archives.glob('*.zip')},results=g,wall_seconds=time.perf_counter()-t0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 a.out.write_text(json.dumps(output,indent=2))
if __name__=='__main__':
 ap=ArgumentParser()
 for k in ('archives','manifest','poses','out'):ap.add_argument(k,type=Path)
 ap.add_argument('source_role');main(ap.parse_args())
