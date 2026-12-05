"""T122: pair-first metadata reservation for T121 transfer. Research only.
No model predictions enter selection. No TEST. No corpus or weights published.
"""
import collections, itertools, json
import numpy as np
import t121_visibility_transfer as p

b, rank, t = p.b, p.rank, p.t
RESERVED = []
MAX_PAIRS_PER_GROUP = 12
MIN_GROUPS = 4
MIN_PAIRS = 16

def emit(stage, **kw):
    print("T122 "+json.dumps(dict(stage=stage,**kw),sort_keys=True,allow_nan=False),flush=True)

def select_pairs(rr, match, disjoint, key, cap=MAX_PAIRS_PER_GROUP):
    # Pair before thinning intervals. Competing deterministic greedy orderings
    # depend exclusively on metadata, not predictions or admission outcomes.
    rr=sorted(rr,key=lambda q:key(q["id"]))
    edges=[(a,c) for a,c in itertools.combinations(rr,2) if match(a,c)]
    degree=collections.Counter(q["id"] for e in edges for q in e)
    def ident(e): return "|".join(sorted(q["id"] for q in e))
    def end(e): return max(float(q["end"]) for q in e)
    def dur(e): return sum(float(q["end"])-float(q["start"]) for q in e)
    orders=[
        sorted(edges,key=lambda e:(end(e),key(ident(e)))),
        sorted(edges,key=lambda e:(sum(degree[q["id"]] for q in e),end(e),key(ident(e)))),
        sorted(edges,key=lambda e:(dur(e),key(ident(e)))),
    ]+[sorted(edges,key=lambda e:key(str(i)+":"+ident(e))) for i in range(16)]
    best=[]
    for order in orders:
        chosen=[]; occupied=[]
        for a,c in order:
            if all(disjoint(q,z,0.) for q in (a,c) for z in occupied):
                chosen.append((a,c));occupied.extend((a,c))
            if len(chosen)>=cap:break
        if len(chosen)>len(best):best=chosen
    assert len({q["id"] for e in best for q in e})==2*len(best)
    assert all(match(*e) for e in best)
    assert all(disjoint(a,c,0.) for a,c in itertools.combinations([q for e in best for q in e],2))
    return best,len(edges)

def selftest():
    # A bad clip overlaps two usable clips; thinning before matching may lose both.
    r=[dict(id=i,start=a,end=z) for i,a,z in [('x',0,5),('a',0,2),('b',3,5),('c',7,9),('d',10,12)]]
    dj=lambda a,c,gap=0: a['end']+gap<=c['start'] or c['end']+gap<=a['start']
    mt=lambda a,c: a['id']!='x' and c['id']!='x' and dj(a,c,1)
    pairs,ne=select_pairs(r,mt,dj,b.H)
    assert len(pairs)==2 and ne==6
    rev,_=select_pairs(list(reversed(r)),mt,dj,b.H)
    assert pairs==rev
    emit('selftest',synthetic=True,pairs=len(pairs),edges=ne,input_order_invariant=True)

def choose(rows):
    # Retain the exact T121 training set. T121 stopped before fitting or scoring.
    tr,old_val=ORIGINAL_CHOOSE(rows)
    ex=set(); hist=collections.defaultdict(list)
    for seed in (105,106,108,109,110):
        b.SEED=seed
        for g,pp in b.pair_rows([r for r in rows if r["id"] not in ex],"dev",8):
            for a,z in pp:
                ex.update((a["id"],z["id"]));hist[g].extend((a,z))
    _,dv,_=rank.select(rows)
    for g,pp in dv:
        for a,z in pp:hist[g].extend((a,z))
    buckets=collections.defaultdict(list)
    for r in rows:
        if r["split"]!="dev" or not r["video_ref"] or not r["text"].strip():continue
        if 1.5<=b.duration(r)<=15 and all(rank.disjoint(r,a,0.) for a in hist[r["video_ref"]]):
            buckets[r["video_ref"]].append(r)
    counts=[]
    RESERVED.clear()
    for g,rr in sorted(buckets.items()):
        # Cache text vectors: rank.match has the same duration/gap/distance checks.
        vectors={r["id"]:b.textvec(r["text"]) for r in rr}
        def match(a,c):
            da,dc=b.duration(a),b.duration(c)
            return max(da,dc)<=1.22*min(da,dc) and rank.disjoint(a,c) and np.linalg.norm(vectors[a["id"]]-vectors[c["id"]])>=.45
        pp,ne=select_pairs(rr,match,rank.disjoint,b.H)
        counts.append(dict(group=b.H(g)[:16],eligible=len(rr),edges=ne,pairs=len(pp)))
        if len(pp)>=2: RESERVED.append((g,pp))
    val=[q for g,pp in RESERVED for e in pp for q in e]
    assert not {r["video_ref"] for r in tr}&{r["video_ref"] for r in val}
    assert len({r["id"] for r in tr+val})==len(tr)+len(val)
    emit('metadata_reservation',groups=counts,old_selected=len(old_val),selected=len(val),
         pair_groups=len(RESERVED),pairs=len(val)//2,
         pair_hash=b.H("\n".join(a["id"]+"|"+c["id"] for _,pp in RESERVED for a,c in pp)),
         train_hash=b.H("\n".join(q["id"] for q in tr)),test_used=False)
    if len(RESERVED)<MIN_GROUPS or len(val)//2<MIN_PAIRS:
        emit('blocked_before_pose_download',reason='not enough metadata-compatible pairs')
        return tr,[]
    return tr,val

def frozen_pairs(rows):
    # No replacement based on geometry, confidence, or scores. A missing clip
    # invalidates its preregistered pair. Groups with <2 admitted pairs excluded.
    ids={q["id"] for q in rows}; groups=[]; counts=[]
    for g,pp in RESERVED:
        valid=[(a,c) for a,c in pp if a["id"] in ids and c["id"] in ids]
        counts.append(dict(group=b.H(g)[:16],reserved=len(pp),admitted=len(valid)))
        if len(valid)>=2:groups.append((g,valid))
    emit('frozen_admission',groups=counts,pairs=sum(len(pp) for _,pp in groups),
         pair_groups=len(groups),replacement=False)
    return groups

ORIGINAL_CHOOSE=p.choose
if __name__=="__main__":
    selftest()
    p.choose=choose
    t.rebuild_pairs=frozen_pairs
    p.main()
