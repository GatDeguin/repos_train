import argparse,hashlib,json,time,resource,sys
from pathlib import Path
import numpy as np
from net_numpy import NumpyNet
from tokenizer import Tokenizer
from visual import change,features
from run import pair_scores
from lex_h543_extract import detect
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(a):
 t0=time.perf_counter();dev=[r for r in json.loads(a.manifest.read_text()) if r['split']=='development' and r['id'] not in ('sign_166','sign_464')]
 assert len(dev)==14
 sp=Tokenizer((a.weights/'text.model').read_bytes());classes=[r['label'] for r in dev]
 toks=[sp.encode(s)+[2] for s in classes];assert all(sp.decode(t[:-1])==c for t,c in zip(toks,classes))
 qs=[];qc=[]
 for r in dev:
  v=a.media/(r['id']+'.mp4');p=a.out/(r['id']+'.npz')
  if not p.exists():
   xy,m,t,d=detect(v);np.savez_compressed(p,xy=xy,mask=m,t=t,d=d)
  else:
   with np.load(p) as z:xy,m,t,d=z['xy'],z['mask'],z['t'],float(z['d'])
  qc.append(dict(id=r['id'],source_sha256=h(v),hand_ticks=int(m[:,33:75].any(axis=1).sum()),shoulders_ticks=int(m[:,11:13].all(axis=1).sum()),samples=len(m)))
  qs.append((xy,m,t,d))
 result={}
 for model in ('511203_ce_raw','511204_ce_raw'):
  w=a.weights/(model+'.safetensors');assert h(w)==json.loads((a.weights/'frozen.json').read_text())['models'][model]['sha256']
  net=NumpyNet.from_bytes(w.read_bytes());cr={}
  for cond in ('original','blank','zero','static','shuffle','reverse','wrong_source'):
   ranks=[];pred=[];times=[];emitted=0;correct=0;in_text=0;ties=0
   import re
   for j,q in enumerate(qs):
    s=time.perf_counter();z=net.encode(features(change(q,cond,dev[j]['id'],qs[(j+1)%len(qs)])))
    vals=np.asarray(pair_scores(net,z,toks));order=np.argsort(-vals,kind='stable')
    times.append((time.perf_counter()-s)*1e3)
    y=sp.decode(net.greedy(z,limit=123)[0]);words=re.findall(r'[^\W\d_]+',y.casefold())
    emitted+=bool(y);correct+=words==[classes[j]];in_text+=classes[j] in words;ties+=float(np.min(np.abs(np.diff(vals[order]))))<1e-9
    ranks.append(list(order).index(j)+1);pred.append(int(order[0]))
   f=[2*int(y==j)/(1+pred.count(j)) for j,y in enumerate(pred)]
   cr[cond]={'n':len(qs),'top1':ranks.count(1),'top3':sum(i<=3 for i in ranks),'top5':sum(i<=5 for i in ranks),'macro_f1':float(np.mean(f)),'coverage_forced':1,'abstentions_forced':0,'conditional_precision':ranks.count(1)/len(qs),'open_greedy_exact_token_sequence':correct,'open_greedy_correct_explicit_token':in_text,'open_greedy_emitted':emitted,'any_tied_ranks':ties,'per_label_rank':dict(zip(classes,ranks)),'per_label_top1':dict(zip(classes,[classes[i] for i in pred])),'forced_decoder_ms_p50_after_pose':float(np.median(times)),'forced_decoder_ms_p95_after_pose':float(np.quantile(times,.95))}
  result[model]=cr
 output={'inputs':'14 development HandUp source B frontal single-view; no reserved media','class_labels':classes,'manifest_sha256':h(a.manifest),'extractor':'legacy MediaPipe Holistic 0.10.21 full RGB frame, 48 equally spaced instants; visible shoulders; 104 H543 landmarks selected by T52','method':'fixed frozen teacher-forced average log-probability including EOS + standalone greedy','by_model':result,'qc':qc,'wall_seconds':time.perf_counter()-t0,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 (a.out/'metrics.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 for k in ('manifest','media','weights','out'):ap.add_argument(k,type=Path)
 a=ap.parse_args();a.out.mkdir(exist_ok=True);run(a)
