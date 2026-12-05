"""Frozen forced-choice decoder for the ten isolated single-word Spanish numerals.
No fitting, threshold setting, or test access. Reuses validated encoder and targets.
"""
import argparse,hashlib,json,time,resource
from pathlib import Path
import numpy as np
from run import NumpyNet,Tokenizer,pair_scores
from visual import change,features
LABELS='uno dos tres cuatro cinco seis siete ocho nueve diez'.split()
CONDS=('original','blank','zero','static','shuffle','reverse','wrong_source')
def run(root,poses,out):
 start=time.perf_counter()
 sp=Tokenizer((root/'text.model').read_bytes())
 toks=[sp.encode(s)+[2] for s in LABELS]
 qs=[]
 for i in range(1,11):
  with np.load(poses/f'{i:02d}.pose.npz',allow_pickle=False) as z:
   qs.append((z['xy'],z['mask'],z['t'],float(z['duration'])))
 result={}
 for model in ('511203_ce_raw','511204_ce_raw'):
  w=(root/(model+'.safetensors')).read_bytes()
  h=hashlib.sha256(w).hexdigest(); assert h==json.loads((root/'frozen.json').read_text())['models'][model]['sha256']
  net=NumpyNet.from_bytes(w);results={}
  for cond in CONDS:
   ranks=[];preds=[];times=[];min_score_separation=[]
   for j,q in enumerate(qs):
    tic=time.perf_counter()
    vals=np.asarray(pair_scores(net,net.encode(features(change(q,cond,'HandUp-'+str(j+1),qs[(j+1)%len(qs)]))),toks))
    times.append(1000*(time.perf_counter()-tic));assert vals.shape==(10,) and np.isfinite(vals).all()
    order=np.argsort(-vals,kind='stable');min_score_separation.append(float(np.min(np.abs(np.diff(vals[order])))))
    ranks.append(order.tolist().index(j)+1);preds.append(int(order[0])+1)
   res={'n':10,'top1':sum(k<=1 for k in ranks),'top3':sum(k<=3 for k in ranks),'top5':sum(k<=5 for k in ranks),'n_tied_rankings':sum(d<1e-9 for d in min_score_separation),'min_abs_ranking_separation':min(min_score_separation),'per_value_1_to_10_ranks':ranks,'per_value_1_to_10_predicted_values':preds,'median_ms_feature_encode_plus_score_all_ten':float(np.median(times)),'p95_ms':float(np.quantile(times,.95)),'coverage':1.,'abstentions':0}
   f1=[]
   for i in range(1,11):
    tp=int(preds[i-1]==i);f1.append(2*tp/(1+preds.count(i)))
   res.update(macro_f1=float(np.mean(f1)),conditional_precision_value=res['top1']/10,distinct_top1_values=len(set(preds)));results[cond]=res
  result[model]={'sha256':h,'conditions':results}
 output={'bank':'HandUp, validation one source, one clip per value 1..10, signer identity unverified','target_labels':LABELS,'method':'fixed teacher-forced mean token log-likelihood incl EOS, no prompt or prior correction; sorted descending, natural-order tie-break; coverage forced 1 including blank; no calibration','by_model':result,'wall_seconds':time.perf_counter()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss};out.write_text(json.dumps(output,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('root','poses','out'):p.add_argument(k,type=Path)
 a=p.parse_args();run(a.root,a.poses,a.out)
