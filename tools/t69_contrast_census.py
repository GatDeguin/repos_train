"""T69: metadata-only feasibility of repeated, controlled textual contrasts.
No pose/video reads. No caption text, token identities or per-clip IDs exported.
Textual substitution is a weak candidate signal, NOT a sign-to-word alignment.
"""
import collections as C
import csv,hashlib,io,json,math,random,re,sys,unicodedata,urllib.request

REV="2d50746aac2d6640a5d955e26264424b93401a28"
ANNOT_SHA="4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"
URL=f"https://huggingface.co/datasets/pedroodb/glosl-lsat/resolve/{REV}/annotations.csv"
HASHES={"T63":"c643f393c7680c2a2a4859b17db0a53bf772aedfd5f0aadd860f3fb7a3463a64",
        "T64":"c3f07eb1461281250e1e6b8269a4c46ab68815b3394cbbe715f485c83733c8e1",
        "T67":"f63e45f1948708d2f66df64ef48cef87daf1c7842ebc6112ea33fcc22111f065",
        "T68":"d8d49aadb09f7b2dd774e69769115adca0582681d2145fe8cc8aed945acb5f0c"}
SIGNED_CAND={"65f7b9eba79f5dad","77bb26d8103a5207","ce67537e3a6759ae","d241ad24b3fc6a73",
             "ee95e46f7dc8bcb8","f5a1b41199f3dc14","f9e7021b07d1853a","fa47af0f446ad8ce"}

def sha(x):return hashlib.sha256(x).hexdigest()
def h(s):return sha(s.encode())
def emit(tag,d):print("T69_"+tag,json.dumps(d,sort_keys=True,allow_nan=False),flush=True)
def toks(s):
    s=unicodedata.normalize("NFC",s.casefold())
    return tuple(t for t in re.findall(r"[^\W_]+",s,flags=re.UNICODE) if len(t)>1 or t.isdigit())
def gap(a,b):return max(a["a"],b["a"])-min(a["b"],b["b"])
def eligible(raw):
    assert sha(raw)==ANNOT_SHA
    rows=[]
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"),newline="")):
        if r["split"]!="train":continue
        try:
            a,b=float(r["start"]),float(r["end"]);n=int(r["n_frames"]);fps=float(r["fps"]);d=n/fps
            ts=toks(r["text"])
            if not (all(map(math.isfinite,(a,b,d,fps))) and b>a and 1.3<=d<=20 and 2<=len(ts)<=45 and r["video_ref"]):continue
            rows.append(dict(id=r["id"],video_ref=r["video_ref"],a=a,b=b,duration=d,
               tokens=ts,words=set(ts),text_hash=h(" ".join(ts)),fps=fps,n_frames=n))
        except (ValueError,TypeError,KeyError,ZeroDivisionError):continue
    assert len({r["id"] for r in rows})==len(rows)
    return rows

# Reproduce the previous T30 metadata selector exactly, then require actual
# historical plan hashes before using its exclusions.
def pair_select(rows,limit,seed,used_text):
    g=C.defaultdict(list)
    for r in rows:
        if r["text_hash"] not in used_text:g[r["video_ref"]].append(r)
    rng=random.Random(seed);keys=sorted(g);rng.shuffle(keys);edges={}
    for ep in keys:
        ls=sorted(g[ep],key=lambda r:r["id"]);options=[]
        for i,a in enumerate(ls):
            local=[]
            for b in ls[i+1:]:
                if a["text_hash"]==b["text_hash"] or gap(a,b)<1.:continue
                dur=abs(a["duration"]-b["duration"])/max(a["duration"],b["duration"])
                ln=abs(len(a["tokens"])-len(b["tokens"]))/max(len(a["tokens"]),len(b["tokens"]))
                if dur>.20 or ln>.40:continue
                j=len(a["words"]&b["words"])/len(a["words"]|b["words"])
                if j>.45 or not (a["words"]-b["words"] and b["words"]-a["words"]):continue
                local.append((dur+ln*.35,j,a["id"],b["id"],dur,ln,a,b))
            options.extend(sorted(local,key=lambda q:q[:4])[:24])
        edges[ep]=C.deque(sorted(options,key=lambda q:q[:4]))
    selected=[];occupied=C.defaultdict(list);used=set();seen=set(used_text)
    while len(selected)<limit:
        added=0
        for ep in keys:
            while edges[ep]:
                _,j,_,__,dur,ln,a,b=edges[ep].popleft()
                if a["id"] in used or b["id"] in used or a["text_hash"] in seen or b["text_hash"] in seen:continue
                if any(gap(r,s)<1. for r in (a,b) for s in occupied[ep]):continue
                members=[a,b]
                if rng.random()<.5:members.reverse()
                selected.append({"episode":ep,"members":members})
                occupied[ep].extend([a,b]);used.update([a["id"],b["id"]]);seen.update([a["text_hash"],b["text_hash"]]);added+=1
                break
            if len(selected)>=limit:break
        if not added:break
    return selected

def select(rows,groups,limits,seed,exclude=()):
    out={};seen=set();exclude=set(exclude)
    for s,n in limits:
        out[s]=pair_select([r for r in rows if r["video_ref"] in groups[s] and r["id"] not in exclude],n,seed+len(seen),seen)
        seen.update(r["text_hash"] for q in out[s] for r in q["members"])
    return out
def digest(pp):
    return h(json.dumps({s:[r["id"] for q in v for r in q["members"]] for s,v in pp.items()},sort_keys=True))
def members(pairs):return [r for p in pairs for r in p["members"]]

def scopes(rr):
    counts=C.Counter(r["video_ref"] for r in rr)
    keys=sorted(k for k,n in counts.items() if n>=30);random.Random(301202).shuffle(keys)
    retired=set()
    for k in keys:
        retired.add(k)
        if len(retired)>=6 and sum(counts[e] for e in retired)>=440:break
    g60=sorted(set(counts)-retired,key=lambda k:h("T60"+k))
    g62=sorted(set(g60[12:]),key=lambda k:h("T62"+k))
    pool=set(g62[12:]);plans={};groups={}
    for name,n,lim,seed in (("T63",5,144,631200),("T64",4,180,641200)):
        g=sorted(pool,key=lambda k:h(name+k))
        groups[name]={"holdout":set(g[:n]),"cal":set(g[n:2*n]),"fit":set(g[2*n:])}
        plans[name]=select(rr,groups[name],(("holdout",6*n),("cal",6*n),("fit",lim)),seed)
    cand=sorted((k for k in pool if h(k)[:16] in SIGNED_CAND),key=lambda k:h("T67"+k));assert len(cand)==8
    groups["T67"]={"holdout":set(cand[:4]),"cal":set(cand[4:]),"fit":pool-set(cand)}
    plans["T67"]=select(rr,groups["T67"],(("holdout",24),("cal",24),("fit",180)),671200)
    excluded={r["id"] for pp in plans.values() for v in pp.values() for r in members(v)}
    groups["T68"]={s:{q["episode"] for q in v} for s,v in plans["T67"].items()}
    plans["T68"]=select(rr,groups["T68"],(("holdout",30),("cal",30),("fit",240)),681200,excluded)
    for name,pp in plans.items():assert digest(pp)==HASHES[name],"prior replay mismatch "+name
    g=sorted({p["episode"] for p in plans["T64"]["fit"]},key=lambda x:h("T67"+x))
    recurrence_val=set(g[:max(3,len(g)//3)])
    recurrent=[q for q in plans["T64"]["fit"] if q["episode"] in recurrence_val];assert len(recurrent)==59
    quarantine=C.defaultdict(list)
    for name in ("T63","T67"):
        for stage in ("cal","holdout"):
            for r in members(plans[name][stage]):quarantine[r["video_ref"]].append((r["id"],r["a"],r["b"]))
    for r in members(recurrent):quarantine[r["video_ref"]].append((r["id"],r["a"],r["b"]))
    def clear(r):
        return all(r["id"]!=i and (r["b"]+1<=a or b+1<=r["a"]) for i,a,b in quarantine[r["video_ref"]])
    # Reconstruct the active T68B's recording partition before touching any geometry.
    e=[r for r in rr if r["video_ref"] in groups["T64"]["fit"] and clear(r)
       and r["fps"]>=16 and r["n_frames"]/r["fps"]>=20/16]
    cnt=C.Counter(r["video_ref"] for r in e)
    g=sorted((k for k,n in cnt.items() if n>=20),key=lambda k:h("T68"+k));assert len(g)>=9
    geom_hold=set(g[:3]);geom_cal=set(g[3:6]);geom_fit=set(g[6:])
    # Strict source pool: no use of a recent evaluation recording, except as
    # explicitly quarantined historical FIT intervals; exclude T68B CAL/holdout.
    for r in members(plans["T68"]["cal"]+plans["T68"]["holdout"]):
        quarantine[r["video_ref"]].append((r["id"],r["a"],r["b"]))
    strict_groups=geom_fit&groups["T68"]["fit"]
    strict=[r for r in e if r["video_ref"] in strict_groups and clear(r)]
    # Larger descriptive pool uses only T68B FIT, still not globally blind.
    descriptive=[r for r in e if r["video_ref"] in geom_fit and clear(r)]
    result={"replayed_plan_hashes":{n:digest(v) for n,v in plans.items()},
            "strict_recordings":len(strict_groups),"strict_rows":len(strict),
            "descriptive_fit_recordings":len(geom_fit),"descriptive_fit_rows":len(descriptive),
            "excluded_geometry_holdout_recordings":len(geom_hold),"excluded_geometry_cal_recordings":len(geom_cal),
            "quarantine_entries":sum(map(len,quarantine.values()))}
    return {"all_historical_train_descriptive":rr,"quarantined_geometry_fit":descriptive,"quarantined_common_fit":strict},result

def census(rows,max_span):
    # Every pair has exactly the same normalized surrounding context and differs
    # at one contiguous span of equal length. Both captions occur in the same
    # recording, so recording ID alone cannot choose the two alternatives.
    buckets=C.defaultdict(list)
    for r in rows:
        ts=r["tokens"]
        for span in range(1,max_span+1):
            if len(ts)-span<3:continue
            for i in range(len(ts)-span+1):
                ctx=(ts[:i],ts[i+span:])
                cue=ts[i:i+span]
                buckets[(r["video_ref"],ctx,span)].append((cue,r))
    contrasts=C.defaultdict(list);pair_count=0;seen=set();contexts=set()
    for (ep,ctx,span),items in buckets.items():
        if len({cue for cue,r in items})<2:continue
        for i,(a,u) in enumerate(items):
            for b,v in items[i+1:]:
                if a==b or u["id"]==v["id"] or gap(u,v)<1.:continue
                if abs(u["duration"]-v["duration"])/max(u["duration"],v["duration"])>.25:continue
                key=(tuple(sorted((u["id"],v["id"]))),tuple(sorted((a,b))),ctx)
                if key in seen:continue
                seen.add(key);pair_count+=1;contexts.add((ep,ctx))
                contrasts[tuple(sorted((a,b)))].append((ep,ctx,u["id"],v["id"]))
    eligible=0;cycles=0;repeated_contexts=0;repeat_recs=set();disjoint=[];used=set()
    for cue,items in sorted(contrasts.items(),key=lambda kv:h(repr(kv[0]))):
        # Need different recordings AND different surrounding contexts.
        edges=[]
        for i,a in enumerate(items):
            for b in items[i+1:]:
                if a[0]!=b[0] and a[1]!=b[1] and len({a[2],a[3],b[2],b[3]})==4:
                    edges.append((a,b))
        if not edges:continue
        eligible+=1;cycles+=len(edges);repeated_contexts+=len({q[1] for q in items});repeat_recs.update(q[0] for q in items)
        for a,b in sorted(edges,key=lambda q:h(repr(q))):
            keys={a[2],a[3],b[2],b[3]}
            if keys&used:continue
            used.update(keys);disjoint.append((a[2],a[3],b[2],b[3]))
    return {"clips":len(rows),"recordings":len({r["video_ref"] for r in rows}),
        "max_substitution_span":max_span,"matched_text_pairs":pair_count,
        "recording_contexts":len(contexts),"distinct_unordered_contrasts":len(contrasts),
        "recurrent_contrasts_different_recording_and_context":eligible,
        "possible_cycles":cycles,"recurrent_contexts":repeated_contexts,"recordings_with_cycles":len(repeat_recs),
        "greedy_clip_disjoint_cycles":len(disjoint),"cycle_plan_sha256":h(json.dumps(disjoint))}

def smoke():
    def row(i,ep,txt,t):
        ts=toks(txt)
        return {"id":i,"video_ref":ep,"tokens":ts,"a":t,"b":t+2,"duration":2.}
    # One repeated contrast in distinct contexts/recordings; one isolated contrast.
    r=[row("a","e1","necesitamos tomar agua ahora",0),row("b","e1","necesitamos tomar leche ahora",5),
       row("c","e2","mañana podemos comprar agua fresca",0),row("d","e2","mañana podemos comprar leche fresca",5),
       row("e","e3","hoy pueden llevar pan fresco",0),row("f","e3","hoy pueden llevar arroz fresco",5)]
    q=census(r,1)
    assert q["matched_text_pairs"]==3 and q["recurrent_contrasts_different_recording_and_context"]==1 and q["greedy_clip_disjoint_cycles"]==1
    q=census(r[:2],1);assert q["possible_cycles"]==0
    # No positive from repeated phrase alone or overlapping clips.
    q=census([r[0],row("g","e1","necesitamos tomar leche ahora",1)],1);assert q["matched_text_pairs"]==0
    emit("SMOKE",{"passed":True,"scope":"synthetic metadata fixtures only"})
def main():
    smoke()
    with urllib.request.urlopen(urllib.request.Request(URL,headers={"User-Agent":"SLT-LSA research metadata census"}),timeout=45) as f:
        raw=f.read(24*1024*1024+1)
    assert len(raw)<=24*1024*1024
    rr=eligible(raw);pools,audit=scopes(rr)
    emit("PROTOCOL",{"revision":REV,"annotation_sha256":sha(raw),"script_sha256":sha(open(__file__,"rb").read()),
        **audit,"scope":"TRAIN metadata only, no geometry or model training, no globally blind claim",
        "criterion":"same-recording captions with identical normalized context, 1 or 2 contiguous equal-length substituted tokens, >=3 shared tokens, >=1s gap and <=25% duration mismatch; contrast must recur in distinct recording and context; not a semantic fact or seña-palabra claim"})
    for name,rows in pools.items():
        for span in (1,2):emit("CENSUS",{"pool":name,**census(rows,span)})
    emit("COMPLETE",{"official_test_geometry_opened":False,"test_text_used":False,"trained":False,"raw_captions_exported":False,"promotion":False})
if __name__=="__main__":
    if "--smoke" in sys.argv:smoke()
    else:main()
