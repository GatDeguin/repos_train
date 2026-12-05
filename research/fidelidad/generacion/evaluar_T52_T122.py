"""Evalúa los dos modelos T52 congelados sobre la reserva DEV T122. Las poses y frases son locales."""
import argparse,concurrent.futures,hashlib,json,os,sys,time,zipfile,tempfile,resource
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlsplit
import numpy as np
from scipy.special import logsumexp
from evaluar_T52 import EXPECTED,MODELS,MODES,H,screen,similar
from metrics_t52 import scores

PAIR_SHA='9e3d333b83353672f062cffd957752b1817f847235c327e82f07bb6deca11771'
REVISION='2d50746aac2d6640a5d955e26264424b93401a28'
def acquire(row,cache):
    url=row['pose_url']
    assert row['split']=='dev' and urlsplit(url).hostname=='huggingface.co' and REVISION in url
    path=cache/(H(row['id'])+'.pose')
    if path.exists():return path.read_bytes()
    for attempt in range(3):
        try:
            with urlopen(url,timeout=35) as response:
                assert response.status==200
                raw=response.read(257*1024*1024)
            assert 0<len(raw)<256*1024*1024
            tmp=path.with_suffix('.partial');tmp.write_bytes(raw);tmp.replace(path)
            return raw
        except (ValueError,OSError):
            if attempt==2: raise
            time.sleep(attempt+1)
def contrast(values):
    a=np.array(values).reshape(-1,2);eps=1e-8
    return dict(pairs=len(a),clips=a.size,clips_correct=int((a>eps).sum()),individual_ties=int((np.abs(a)<=eps).sum()),
                reciprocal=int(np.all(a>eps,axis=1).sum()),both_wrong=int(np.all(a< -eps,axis=1).sum()),
                joint_correct=int((a.sum(1)>eps).sum()),joint_ties=int((np.abs(a.sum(1))<=eps).sum()))
def teacher_score(context,net,target):
    target=np.array(target+[2],dtype=np.int64);out=net.logits(context,[1]+target[:-1].tolist()).astype(np.float64)
    return float(np.mean(out[np.arange(len(target)),target]-logsumexp(out,axis=1)))
def run(root,manifest,cache,output):
    start=time.perf_counter();os.umask(0o077)
    banks=json.loads(manifest.read_text());pairs=[(g['group'],a,b) for g in banks for a,b in g['pairs']]
    assert len(banks)==3 and len(pairs)==29 and H('\n'.join(a['id']+'|'+b['id'] for _,a,b in pairs))==PAIR_SHA
    flat=[r for _,a,b in pairs for r in (a,b)];assert len({r['id'] for r in flat})==58
    donors=[r for g in banks for i in range(len(g['pairs'])) for r in g['pairs'][(i+1)%len(g['pairs'])]]
    assert all(r['id']!=d['id'] and r['video_ref']==d['video_ref'] for r,d in zip(flat,donors))
    for name in ['SLT_LSA_T102_evidencia.zip','SLT_LSA_T52_CAL_pesos_evidencia_privada.zip']:assert H((root/name).read_bytes())==EXPECTED[name]
    with tempfile.TemporaryDirectory() as tmp,zipfile.ZipFile(root/'SLT_LSA_T102_evidencia.zip') as z:
        for n in ('tokenizer','visual','net_numpy'):(Path(tmp)/(n+'.py')).write_bytes(z.read('forced_facts/'+n+'.py'))
        sys.path.insert(0,tmp)
        from net_numpy import NumpyNet
        from tokenizer import Tokenizer
        from visual import change,features,pose
        sys.path.pop(0)
    with zipfile.ZipFile(root/'SLT_LSA_T52_CAL_pesos_evidencia_privada.zip') as z:
        names=MODELS;token=Tokenizer(z.read('text.model'))
        nets={n:NumpyNet.from_bytes(z.read(n+'.safetensors')) for n in names}
        model_h={n:H(z.read(n+'.safetensors')) for n in names}
        assert all(model_h[n]==json.loads(z.read('frozen.json'))['models'][n]['sha256'] for n in names)
        history={r['episode'] for split in ('fit','cal') for r in json.loads(z.read(split+'_acquisition.json'))}
        assert not history.intersection({g['group'] for g in banks})
    cache.mkdir(parents=True,exist_ok=True,mode=0o700)
    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        inputs=dict(zip([r['id'] for r in flat],pool.map(lambda r:acquire(r,cache),flat)))
    receipts={k:H(buf) for k,buf in inputs.items()};q={k:pose(buf) for k,buf in inputs.items()}
    receipt=H('\n'.join(k+':'+receipts[k] for k in sorted(receipts)))
    refs=[r['text'] for r in flat];tgts=[token.encode(s) for s in refs]
    groupcodes=[H(g)[:16] for g,a,b in pairs]
    res={'reserved_pairs':29,'recordings':3,'admitted':len(q),'pair_sha256':PAIR_SHA,'pose_receipt_sha256':receipt,'bytes':sum(map(len,inputs.values())),
         'protocol_sha256':H(Path(__file__).with_name('protocolo_T52_T122.json').read_bytes()),'source_revision':REVISION,
         'model_sha256':model_h,'official_test':0,'signer_certified':False,'promotion':False,'models':{}}
    bert_inputs=[]
    for name,net in nets.items():
        ms={};res['models'][name]=ms;clean=None
        for mode in MODES:
            out=[];tt=[];lat=[];teacher_ms=[];eos_count=0
            for i,r in enumerate(flat):
                tic=time.perf_counter()
                s=change(q[r['id']],mode,r['id'],q[donors[i]['id']]);ctx=net.encode(features(s))
                ids,eos=net.greedy(ctx);eos_count+=int(eos);hyp=token.decode(ids);out.append(hyp)
                lat.append(1000*(time.perf_counter()-tic))
                tic=time.perf_counter()
                tt.append(teacher_score(ctx,net,tgts[i])-teacher_score(ctx,net,tgts[i^1]))
                teacher_ms.append(1000*(time.perf_counter()-tic))
            if mode=='original':clean=list(out)
            oo=[similar(h,refs[i])-similar(h,refs[i^1]) for i,h in enumerate(out)]
            samples=list(zip(refs,out));m=screen(samples);m.update(scores(samples))
            co=lambda vals: {g:contrast(np.asarray(vals).reshape(-1,2)[np.asarray(groupcodes)==g]) for g in sorted(set(groupcodes))}
            m.update(p50_ms=float(np.percentile(lat,50)),p95_ms=float(np.percentile(lat,95)),teacher_p50_ms=float(np.percentile(teacher_ms,50)),
                   teacher_p95_ms=float(np.percentile(teacher_ms,95)),eos=eos_count,same_as_clean=sum(h==c for h,c in zip(out,clean)),
                   distinct_hyps=len(set(out)),free=contrast(oo),offered=contrast(tt),free_by_recording=co(oo),offered_by_recording=co(tt))
            if mode=='original':
                m['translation_by_recording']={k:screen([p for i,p in enumerate(samples) if groupcodes[i//2]==k]) for k in sorted(set(groupcodes))}
            ms[mode]=m;bert_inputs.append(['dev_T122',name,mode,samples])
    with os.fdopen(os.open(cache/'t122_bert_input.private.json',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),'w') as f:json.dump(bert_inputs,f,ensure_ascii=False)
    res.update(seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    output.write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','manifest','cache','output'):p.add_argument(name,type=Path)
    a=p.parse_args();run(a.root,a.manifest,a.cache,a.output)
