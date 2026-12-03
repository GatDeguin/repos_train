"""Recompute T43-C-N paired historical episode audit using the saved runner ZIP."""
import argparse,hashlib,json,zipfile,numpy as np
p=argparse.ArgumentParser();p.add_argument("archive");a=p.parse_args()
with zipfile.ZipFile(a.archive) as z:
    assert z.testzip() is None
    def read(n):return json.loads(z.read(n))
    m=read("SHA256SUMS.json")
    assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in m.items())
    r=read("report.json");w=read("dev_windows.json")["rows"]
    seeds=(432202,432203,432204)
    d=np.stack([np.asarray(r["window_errors"][f"{s}_raw_original"]["mae"])-np.asarray(r["window_errors"][f"{s}_relation_original"]["mae"]) for s in seeds])
    ep=sorted({x["episode"] for x in w})
    assert d.shape==(3,826) and len(ep)==7 and np.isfinite(d).all()
    mat=np.stack([d[:,[i for i,x in enumerate(w) if x["episode"]==e]].mean(axis=1) for e in ep],axis=1)
    rng=np.random.default_rng(4801);ix=rng.integers(0,len(ep),size=(50000,len(ep)))
    boot=mat.mean(0)[ix].mean(1)
    print(json.dumps({"hashes_verified":len(m),"windows":len(w),"episodes":len(ep),"macro_gain_per_seed":mat.mean(1).tolist(),"positive_episodes_per_seed":(mat>0).sum(1).tolist(),"macro_gain":float(mat.mean()),"bootstrap_percentiles":np.quantile(boot,[.025,.975]).tolist(),"scope":"descriptive historical DEV, no reinference"},indent=2))
