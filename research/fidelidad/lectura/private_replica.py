"""Recover private T116 inputs and rebuild the frozen scratch comparator; no external data needed for fitting."""
import argparse
import concurrent.futures
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
from replay import select, SOURCE
from external_scoring import sha_array, WEIGHTS_SHA, VOCAB_SHA


def load_modules(catalog_client):
    spec=importlib.util.spec_from_file_location('train_data',catalog_client)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules['train_data']=module
    sys.path.insert(0,str(SOURCE))
    import t116_causal_relational as model
    return model, module


def main():
    p=argparse.ArgumentParser()
    for name in ('stage','annotations','catalog_client','storage'):p.add_argument(name)
    p.add_argument('--historical',action='store_true')
    p.add_argument('--workers',type=int,default=16)
    args=p.parse_args()
    store=Path(args.storage);store.mkdir(parents=True,exist_ok=True)
    os.umask(0o077)
    m,cat=load_modules(args.catalog_client)
    with open(args.annotations,encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='train']
    tr,val,sel=select(rows)
    for r in tr+val:r['pose_url']=cat.url_t(r['pose_file'],'pose')
    def loc(r):return store/'cache'/(hashlib.sha256(r['id'].encode()).hexdigest()+'.npz')
    def load_one(r):
        with np.load(loc(r),allow_pickle=False) as d:
            return (d['xy'],d['mask'],str(d['sha']),int(d['nbytes']),None,float(d['fps']))
    if args.stage=='download':
        dest=val if args.historical else tr
        def dl(r):
            path=loc(r)
            if path.exists():
                return 'cached'
            for _ in range(3):
                x,w,sha,size,err,fps=m.n.acquire(r)
                if x is not None:
                    with path.with_suffix('.part').open('wb') as f:
                        np.savez_compressed(f,xy=x,mask=w,sha=np.array(sha),nbytes=np.array(size),fps=np.array(fps))
                    os.replace(path.with_suffix('.part'),path)
                    return 'downloaded'
            return err
        from collections import Counter
        ct=Counter();t=time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs=[pool.submit(dl,r) for r in dest]
            for i,f in enumerate(concurrent.futures.as_completed(futs),1):
                ct[f.result()]+=1
                if i%50==0 or i==len(dest):print(i,dict(ct),round(time.monotonic()-t,1),flush=True)
        return
    if args.stage!='fit':raise ValueError(args.stage)
    source={r['id']:load_one(r) for r in tr}
    train=[r for r in tr if m.old.valid(m.n.fixed(source[r['id']]))]
    vocab=m.prev.vocab(train);vsha=m.b.H(json.dumps(vocab,ensure_ascii=False))
    if len(train)!=472 or vsha!=VOCAB_SHA:raise ValueError(("admission/vocab",len(train),vsha))
    z=[m.n.local(*m.n.transformed(source[r["id"]],"original",r["id"])) for r in train]
    sp=m.n.init_projection(z)
    A,W=m.n.pad([m.n.encode_local(q,sp) for q in z]);Y=m.prev.targets(train,vocab)
    P,C,B=m.p.fit(A,W,Y)
    o=m.n.forward(A,W,P,C)[0]+B
    center=o.mean(0,dtype=np.float64)
    weightsha=sha_array(np.concatenate([q.ravel() for q in (P,C,B)]))
    report=dict(n_train=len(train),selection_sha256=sel,vocab_sha256=vsha,weights_sha256=weightsha,
                historical_weights_sha256=WEIGHTS_SHA,byte_equal=weightsha==WEIGHTS_SHA,
                projection_sha256=[sha_array(q) for q in sp],center_sha256=sha_array(center),
                train_pose_bytes=sum(a[3] for a in source.values()),
                fit_train_receipt=m.b.H("\n".join(k+":"+a[2] for k,a in sorted(source.items()))),
                calibration="global per-factor mean raw original logits, 472 admitted train clips, float64 accumulation")
    # Validate source bytes and every historical grouped control, including in a numerical replica.
    from collections import defaultdict
    valbank={r['id']:load_one(r) for r in val}
    combined={**source, **valbank}
    receipt=m.b.H("\n".join(k+":"+a[2] for k,a in sorted(combined.items())))
    if receipt!="ac645a4037d6eb06084756121fc7808a089ffdea5c72d4b460c3efdeed156c83":raise ValueError(("source receipt",receipt))
    report["historical_source_receipt_646"]=receipt
    grouped=defaultdict(list)
    for a,b in zip(val[::2],val[1::2]):
        if all(m.old.valid(m.n.fixed(valbank[r["id"]])) for r in (a,b)):grouped[a["video_ref"]].append((a,b))
    groups=[(g,pairs) for g,pairs in grouped.items() if len(pairs)>=2]
    vd=[r for _,pp in groups for pair in pp for r in pair]
    y=m.prev.targets(vd,vocab)
    codes=np.array([m.b.H(g)[:16] for g,pp in groups for pair in pp])
    reference=json.loads(Path(__file__).with_name("historical_reference.json").read_text())
    modes={}; groups_match=True
    for mode in reference:
        feat=m.n.bank_features(groups,valbank,mode,sp)
        scores=m.n.forward(*m.n.pad(feat),P,C)[0]+B
        d=np.sum((scores[::2]-scores[1::2])*(y[::2]-y[1::2]),axis=1)
        met=m.old.summarize(d,codes)
        result={key:met[key] for key in ("n","tie","win")}
        result["groups"]={g:[r["win"],r["tie"],r["n"]] for g,r in met["groups"].items()}
        modes[mode]=result
        groups_match &= result==reference[mode]
    w=modes["original"]["win"]
    report.update(historical_pairs=len(vd)//2,historical_joint_correct=w,
        all_historical_groups_and_modes_match=groups_match,historical_validation=modes)
    if (len(vd)//2,w)!=(47,34):raise ValueError(("historical parity failure",report))
    target=store/'checkpoint.npz'
    with target.with_suffix('.part').open('wb') as f:
        np.savez_compressed(f,P=P,C=C,B=B,scale=sp[0],projection=sp[1],mean_logits=center,vocab_json=json.dumps(vocab,ensure_ascii=False))
    os.replace(target.with_suffix('.part'),target)
    report['private_checkpoint_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
    (store/'replica_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
