"""T40: frozen falsification of T39's first-term improvement. No fitting.
New DEV panel excludes planned direct GloSL DEV, hard, recurrence and new
recurrence intervals from T30-39. Historical exposure elsewhere not ruled out.
No TEST data used, no original media or caption sentences exported.
"""
import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="3",OPENBLAS_NUM_THREADS="2")
import collections,hashlib,json,pathlib
import numpy as np
import torch
from safetensors.torch import load_file
import t39_selective as a
from t39_selective import old,bridge,data
P=pathlib.Path("audit_t40");P.mkdir(exist_ok=True);a.P=P;old.P=P
P39=pathlib.Path("t39_frozen");P31=pathlib.Path("t31_frozen");P33=pathlib.Path("t33_frozen");P34=pathlib.Path("t34_frozen")
def read(p):return json.loads(p.read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(n,x):(P/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf-8")
def main():
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True)
    p=read(P39/"protocol.json");f=read(P39/"frozen.json");v=read(P39/"vocab.json");q=read(P34/"frozen.json");q34=read(P34/"protocol.json")
    assert sha(P39/"protocol.json")==f["protocol_sha256"] and sha(P39/"vocab.json")==f["vocab_sha256"]
    assert sha(P34/"frozen.json")==p["parent_frozen_sha256"] and sha(P34/"protocol.json")==q["protocol_sha256"]
    a.VOCAB=v["words"];a.TERM=v["parent_indices"];a.FULL=read(P34/"vocab.json")["words"]
    prior=torch.logit(torch.tensor(v["full_fit_df"],dtype=torch.float32).div(v["full_fit_count"]).clamp(.001,.999))
    heads={};enc={}
    for k,ck in f["heads"].items():
        path=P39/(k+".safetensors");assert sha(path)==ck["sha256"];net=a.Head(len(a.VOCAB),torch.ones(288),prior)
        net.load_state_dict(load_file(str(path)),strict=True);heads[k]=net.eval()
    for k in ("continuous","bag","nuisance"):
        path=P34/(k+".safetensors");assert sha(path)==q["models"][k]["sha256"]
        n=a.a.Atlas(len(a.FULL),k,torch.zeros(len(a.FULL)));n.load_state_dict(load_file(str(path)),strict=True);enc[k]=n.eval()
    raw=data.get(data.SOURCE["lsat"]["annotations"],24*1024*1024);assert hashlib.sha256(raw).hexdigest()==old.ANNOT_SHA
    rows=data.read_t(raw);by={r["id"]:z for r in rows if r["split"] in ("train","dev") and (z:=old.eligible(r)) is not None}
    earlier=read(P31/"protocol.json")["hard_plans"]+read(P33/"protocol.json")["new_recurrence_plans"]+q34["dev_plans"]+q34["recurrence_plans"]
    occupied=collections.defaultdict(list);seen=set()
    for p0 in earlier:
        for r in p0["members"]:occupied[p0["episode"]].append(r["clock"]);seen.add(r["text_sha256"])
    for r in read(P34/"fit_acquisition.json"):
        if r["status"]=="admitted":seen.add(by[r["id"]]["text_hash"])
    pool=[r for r in by.values() if r["split"]=="dev" and all(max(r["a"],s[0])-min(r["b"],s[1])>=1 for s in occupied[r["video_ref"]])]
    planned=old.pair_select(pool,96,401202,seen)
    assert len(planned)>=24
    dump("protocol.json",{"revision":old.REV,"annotation_sha256":old.ANNOT_SHA,"T39_frozen_sha256":sha(P39/"frozen.json"),"T34_frozen_sha256":sha(P34/"frozen.json"),"new_plan":[old.plan(r) for r in planned],"earlier_intervals":sum(map(len,occupied.values())),"pool":len(pool),"seed":401202,"scope":"no fitting, no threshold change; new within direct GloSL lineage only. Earlier historical exposure not excluded. Weak caption term occurrence, not linguistic truth.","primary":"plain top1 vs frequency, plain same-weight static/shuffle/reverse, no geometry; group by recording; replay prior DEV and new nonoverlapping metadata panel separately."})
    print("T40 PLAN",len(pool),len(planned),flush=True)
    gates=dict(f["gates"])
    for kind in ("zero","static","shuffle","reverse"):gates["plain_"+kind]=gates["plain"]
    for k in list(gates):
        if k.startswith("visual_"):gates[k]=gates["visual"]
    for stage,ps in (("replay",bridge.plans_from(q34["dev_plans"],by)),("fresh",planned)):
        rr,_=old.acquire(ps,stage)
        if stage=="replay":
            ref={tuple(r["id"] for r in z["members"]):z for z in read(P39/"dev_acquisition.json") if z["status"]=="admitted"}
            assert len(rr)==len(ref)
            for r in rr:
                k=r["receipt"];assert k["files"]==ref[tuple(x["id"] for x in k["members"])]["files"]
        assert len(rr)>=.65*len(ps)
        ds=old.pack(rr,a.VOCAB,np.ones(len(a.VOCAB),np.float32));out,pair=a.outputs(enc,heads,f["heads"],ds,prior)
        for kind in ("zero","static","shuffle","reverse"):
            x,_,__=a.features(enc["continuous"],ds,False,kind);px,_,__=a.features(enc["continuous"],ds,True,kind)
            out["plain_"+kind]=a.pred(heads["plain"],x,f["heads"]["plain"]["scale"]).flatten(0,1)
            pair["plain_"+kind]=heads["plain"].evidence(px).detach()
        assert torch.equal(out["plain_zero"],out["frequency"])
        assert torch.equal(pair["plain_zero"],torch.zeros_like(pair["plain_zero"]))
        a.report(stage,rr,ds,out,pair,gates)
        if stage=="replay":
            prev=read(P39/"dev_report.json")
            curr=read(P/"replay_report.json")
            for k in prev["metrics"]:
                assert curr["metrics"][k]["budgets"]==prev["metrics"][k]["budgets"]
            print("T40 exact replay counts",len(rr),flush=True)
    assert all(sha(P39/(k+".safetensors"))==z["sha256"] for k,z in f["heads"].items())
    print("T40_COMPLETE",flush=True)
if __name__=="__main__":main()
