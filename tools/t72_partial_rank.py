"""T72: metadata-only partial-context contrast identifiability.
No geometry, captions or lexical identities exported; no model training.
"""
import os
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2")
import collections as C, json, hashlib, pathlib, urllib.request, sys
import numpy as np
import t69_contrast_census as p

THRESHOLDS=(.15,.25,.35)
MAX_V=128
def emit(tag,d):print("T72_"+tag,json.dumps(d,sort_keys=True,allow_nan=False),flush=True)
def select(rows,threshold):
    groups=C.defaultdict(list)
    for r in rows:groups[r["video_ref"]].append(r)
    out=[];used=set();seen=set()
    for ep,items in sorted(groups.items()):
        items=sorted(items,key=lambda x:x["id"]);edges=[]
        for i,a in enumerate(items):
            for b in items[i+1:]:
                if a["text_hash"]==b["text_hash"] or p.gap(a,b)<1:continue
                dur=abs(a["duration"]-b["duration"])/max(a["duration"],b["duration"])
                ln=abs(len(a["tokens"])-len(b["tokens"]))/max(len(a["tokens"]),len(b["tokens"]))
                if dur>.25 or ln>.4:continue
                A,B=a["words"],b["words"]
                if not(A-B and B-A) or len(A&B)<2:continue
                j=len(A&B)/len(A|B)
                if j<threshold:continue
                edges.append((-j,dur+ln*.35,a["id"],b["id"],a,b))
        occupied=[]
        for _,_,__,___,a,b in sorted(edges,key=lambda q:q[:4]):
            if a["id"] in used or b["id"] in used or a["text_hash"] in seen or b["text_hash"] in seen:continue
            if any(p.gap(r,s)<1 for r in (a,b) for s in occupied):continue
            # Sign of the difference is fixed by ID order, never by a model or a cue.
            out.append((a,b));occupied.extend((a,b));used.update((a["id"],b["id"]));seen.update((a["text_hash"],b["text_hash"]))
    assert len(used)==2*len(out)
    return out

def vocabulary(rows):
    n=C.Counter();g=C.defaultdict(set)
    for r in rows:
        for w in r["words"]:n[w]+=1;g[w].add(r["video_ref"])
    return sorted((w for w in n if n[w]>=5 and n[w]<=.5*len(rows) and len(g[w])>=3),key=lambda w:(-n[w],w))[:MAX_V]
def residual_ratios(X):
    """Exact conditional residual norms within the numerical rank tolerance.
    If e_j has a component in the nullspace then column j is explained by other columns.
    Otherwise ||(I-P_others)x_j|| = 1/sqrt((X^T X)^+_jj).
    """
    n,d=X.shape
    if not d:return np.zeros(0),0,0.
    norms=np.linalg.norm(X,axis=0)
    if not n:return np.zeros(d),0,0.
    _,s,v=np.linalg.svd(X,full_matrices=False)
    tol=max(X.shape)*np.finfo(np.float64).eps*(float(s[0]) if len(s) else 1.)
    good=s>tol;r=int(good.sum());vr=v[good]
    lev=(vr*vr).sum(0)
    invdiag=((vr/s[good,None])**2).sum(0) if r else np.zeros(d)
    possible=(norms>0)&(1-lev<1e-8)&(invdiag>0)
    result=np.zeros(d)
    result[possible]=1/(np.sqrt(invdiag[possible])*norms[possible])
    assert np.all(result<=1+1e-7)
    return np.clip(result,0,1),r,tol

def measure(rows,threshold):
    pairs=select(rows,threshold);words=vocabulary(rows);g=sorted({a["video_ref"] for a,b in pairs})
    X=np.array([[float(w in a["words"])-float(w in b["words"]) for w in words] for a,b in pairs],dtype=np.float64).reshape(len(pairs),len(words))
    eps=np.array([a["video_ref"] for a,b in pairs],dtype=str)
    support=np.array([(np.abs(X[eps==k])>0).sum(0) for k in g],dtype=int).reshape(len(g),len(words))
    rec2=(support>=2).sum(0);rec1=(support>=1).sum(0)
    ratio,rank,tol=residual_ratios(X)
    # A cue has at least two contrast edges in each of >=3 recordings.
    recurring=rec2>=3
    strong=recurring&(ratio>=.2)
    # Leave-one-recording-out must leave residual signal and >=2 recordings with >=2 edges.
    robust=strong.copy()
    min_ratio=ratio.copy()
    for k in g:
        a=X[eps!=k];q,_,_=residual_ratios(a)
        min_ratio=np.minimum(min_ratio,q)
        robust&=(q>=.2)&((support[np.array(g)!=k]>=2).sum(0)>=2)
    return {"clips":len(rows),"source_recordings":len({r["video_ref"] for r in rows}),"context_jaccard_min":threshold,
            "disjoint_pairs":len(pairs),"pair_recordings":len(g),"vocab_size":len(words),
            "matrix_shape":list(X.shape),"matrix_rank":rank,"numerical_rank_tolerance":float(tol),
            "nonzero_cues":int((np.abs(X).sum(0)>0).sum()),
            "cues_in_3_recordings":int((rec1>=3).sum()),"cues_2_edges_in_3_recordings":int(recurring.sum()),
            "conditional_ratio_ge_point2":int(strong.sum()),"leave_one_recording_out_robust":int(robust.sum()),
            "min_loo_ratio_for_robust":float(min_ratio[robust].min()) if robust.any() else None,
            "pair_plan_sha256":p.h(json.dumps([(a["id"],b["id"]) for a,b in pairs])),
            "contrast_matrix_sha256":p.sha(X.tobytes()),"max_recording_pairs":int(max(C.Counter(eps.tolist()).values(),default=0)),
            "scope":"finite vocabulary linear identifiability diagnostic only; unmodelled text or visual confounding remains"}
def smoke():
    # Duplicate cue columns: not conditionally identifiable; third orthogonal column survives.
    X=np.array([[1,1,0],[-1,-1,0],[0,0,1],[0,0,-1]],float)
    v,r,_=residual_ratios(X);assert r==2 and np.allclose(v,[0,0,1])
    for shape in ((0,4),(4,0),(2,4)):
        v,r,_=residual_ratios(np.zeros(shape));assert not v.any() and r==0
    x=np.array([[1,0],[1,1],[0,1]],float);q,r,_=residual_ratios(x)
    assert r==2 and np.allclose(q,[np.sqrt(.75),np.sqrt(.75)])
    # Direct residual against other columns must match the algebraic formula.
    rng=np.random.default_rng(7201);X=rng.normal(size=(20,6));q,r,_=residual_ratios(X)
    for i in range(6):
        A=np.delete(X,i,axis=1);v=X[:,i];delta=v-A@np.linalg.lstsq(A,v,rcond=None)[0]
        assert abs(q[i]-np.linalg.norm(delta)/np.linalg.norm(v))<1e-10
    emit("SMOKE",{"passed":True,"scope":"synthetic algebra and rank fixtures only"})
def main():
    smoke()
    with urllib.request.urlopen(urllib.request.Request(p.URL,headers={"User-Agent":"SLT-LSA research metadata audit"}),timeout=45) as f:
        raw=f.read(24*1024*1024+1)
    assert len(raw)<=24*1024*1024
    rows=p.eligible(raw);pools,guards=p.scopes(rows)
    emit("PROTOCOL",{"annotation_sha256":p.sha(raw),"revision":p.REV,"prior_replayed":guards,
        "thresholds":THRESHOLDS,"primary_threshold":.25,"max_vocab":MAX_V,"script_sha256":p.sha(pathlib.Path(__file__).read_bytes()),
        "scope":"TRAIN metadata descriptive, not model fit or global blindness","no_caption_or_id_export":True,
        "admission":">=2 nonoverlapping contrast edges in >=3 recordings, conditional residual norm fraction >=.2 in full and leave-one-recording-out designs",
        "decision":"no semantic fit if strict pool lacks enough recording groups; do not relax quarantine"})
    for name,data in pools.items():
        for th in THRESHOLDS:emit("RESULT",{"pool":name,**measure(data,th)})
    emit("COMPLETE",{"trained":False,"pose_acquired":False,"official_test_geometry_opened":False,"test_text_used":False,"promotion":False})
if __name__=="__main__":
    if "--smoke" in sys.argv:smoke()
    else:main()
