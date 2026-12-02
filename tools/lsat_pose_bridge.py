"""LSA-T GloSL decoder. Preserve source identities, confidence, face, timing and source units.
No sign/word alignment or semantic labels inferred. Output is local-only by default."""
import argparse, collections, concurrent.futures, hashlib, json, pathlib, random
import numpy as np
from pose_format import Pose
import train_data as data

LAYOUT={"POSE_LANDMARKS":33,"FACE_LANDMARKS":468,"LEFT_HAND_LANDMARKS":21,"RIGHT_HAND_LANDMARKS":21}
def decode(raw):
    p=Pose.read(raw)
    offset=0; components={}
    for c in p.header.components:
        if c.name in components:raise ValueError("duplicate component")
        components[c.name]=slice(offset,offset+len(c.points));offset+=len(c.points)
    if {k:s.stop-s.start for k,s in components.items()}!=LAYOUT:
        raise ValueError("unexpected layout "+repr(components))
    dims=p.header.dimensions
    wh=np.asarray([dims.width,dims.height],np.float32)
    if not np.isfinite(wh).all() or (wh<=0).any():raise ValueError("invalid source dimensions")
    arr=np.ma.asarray(p.body.data);conf=np.asarray(p.body.confidence,np.float32)
    if arr.ndim!=4 or arr.shape[1]!=1 or arr.shape[2:]!=(543,3) or conf.shape!=arr.shape[:-1]:
        raise ValueError("unexpected persons/shape "+repr(arr.shape))
    if not np.isfinite(conf).all() or (conf<0).any() or (conf>1.0001).any():
        raise ValueError("confidence outside documented range")
    if not np.isfinite(p.body.fps) or p.body.fps<=0:raise ValueError("invalid source fps")
    xyz=np.asarray(np.ma.getdata(arr)[:,0],np.float32)
    mask=(conf[:,0]>0)&(~np.ma.getmaskarray(arr)[:,0,:,:2].any(-1))&np.isfinite(xyz[:,:,:2]).all(-1)
    # Preserve source z separately; do not assume calibrated 3D or common depth.
    zmask=mask&np.isfinite(xyz[:,:,2])&(~np.ma.getmaskarray(arr)[:,0,:,2])
    xy=np.where(mask[:,:,None],xyz[:,:,:2]/wh,0).astype(np.float32)
    z=np.where(zmask,xyz[:,:,2],0).astype(np.float32)
    ix=np.concatenate([np.arange(components[k].start,components[k].stop) for k in ("POSE_LANDMARKS","LEFT_HAND_LANDMARKS","RIGHT_HAND_LANDMARKS")])
    fx=components["FACE_LANDMARKS"]
    return dict(xy=xy[:,ix],mask=mask[:,ix],confidence=conf[:,0,ix],z_source=z[:,ix],z_mask=zmask[:,ix],
        face_xy=xy[:,fx],face_mask=mask[:,fx],face_confidence=conf[:,0,fx],face_z_source=z[:,fx],face_z_mask=zmask[:,fx],source_dimensions=wh,fps=float(p.body.fps),components={k:v.stop-v.start for k,v in components.items()})

def summary(d):
    x,m=d["xy"],d["mask"]
    assert x.shape==(len(m),75,2) and m.shape==(len(x),75) and np.all(x[~m]==0)
    span=np.linalg.norm(x[:,11]-x[:,12],axis=1);shoulders=m[:,11]&m[:,12]&(span>1e-5)
    # Source slot/wrist agreement diagnostic in a common 2D metric, not proof of identity.
    metric=d["source_dimensions"]/d["source_dimensions"][1]
    span=np.linalg.norm((x[:,11]-x[:,12])*metric,axis=1)
    distances=[];swap_closer=0;common=0
    for h,w,other in [(33,15,16),(54,16,15)]:
        ok=m[:,h]&m[:,w]&m[:,other]&shoulders&(span>1e-5)
        if ok.any():
            a=np.linalg.norm((x[ok,h]-x[ok,w])*metric,axis=1)/span[ok]
            b=np.linalg.norm((x[ok,h]-x[ok,other])*metric,axis=1)/span[ok]
            distances.extend(a.tolist());swap_closer+=int((b+0.10<a).sum());common+=int(ok.sum())
    # Proxy only: V6.2 samples at 15 Hz; source masks/estimator differ.
    ids=np.arange(0,len(x),max(1,int(round(d["fps"]/15))))
    sampled=m[ids];valid=(sampled[:,11]&sampled[:,12]).sum()>=3 and sampled[:,33:].any(1).mean()>=.125 and len(ids)>=12
    return dict(frames=len(x),fps=d["fps"],width=float(d["source_dimensions"][0]),height=float(d["source_dimensions"][1]),
        frames_body=int(m[:,:33].any(1).sum()),frames_any_hand=int(m[:,33:].any(1).sum()),frames_both_hands=int((m[:,33:54].any(1)&m[:,54:75].any(1)).sum()),
        frames_face=int(d["face_mask"].any(1).sum()),frames_shoulders=int(shoulders.sum()),source_wrist_pairs=common,source_wrist_swap_closer=swap_closer,
        wrist_distance_median=float(np.median(distances)) if distances else None,temporal_support_proxy=bool(valid))
def task(row,cache):
    result={"id":row["id"],"episode":row["video_ref"],"split":row["split"]}
    try:
        raw=data.get(row["pose_url"])
        data.check_data(row,"pose",raw)
        d=decode(raw);s=summary(d)
        result.update(s,source_sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),annotation_frames=int(row["n_frames"]),annotation_fps=float(row["fps"]))
        result["frame_count_matches"]=s["frames"]==result["annotation_frames"]
        result["fps_matches"]=abs(s["fps"]-result["annotation_fps"])<.01
        if cache is not None:
            dest=cache/(data.safe_id(row["id"])+".npz")
            np.savez_compressed(dest,**{k:v for k,v in d.items() if k!="components"})
    except Exception as e:result["error"]=f"{type(e).__name__}: {e}"
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument("--split",choices=data.SPLITS,default="train");p.add_argument("--limit",type=int,default=32);p.add_argument("--seed",type=int,default=20261202);p.add_argument("--out",type=pathlib.Path,default=pathlib.Path("audit"));p.add_argument("--cache",type=pathlib.Path,help="optional LOCAL-only decoded tensors");a=p.parse_args()
    if not 1<=a.limit<=128:p.error("pilot limit 1–128")
    raw_annotations=data.get(data.SOURCE["lsat"]["annotations"],24*1024*1024)
    annotation_sha256=hashlib.sha256(raw_annotations).hexdigest()
    expected=json.loads((data.CAT/"audit.json").read_text())["lsat"]["annotations_sha256"]
    if annotation_sha256!=expected:raise ValueError("annotation digest differs from versioned catalog")
    rows=data.read_t(raw_annotations)
    ep={sp:{r["video_ref"] for r in rows if r["split"]==sp} for sp in data.SPLITS}
    overlap={sp+"_"+sq:sorted(ep[sp]&ep[sq]) for i,sp in enumerate(data.SPLITS) for sq in data.SPLITS[i+1:]}
    if any(overlap.values()) or any("" in v for v in ep.values()):raise ValueError("source episode separation not verified")
    grouped=collections.defaultdict(list)
    for r in rows:
        if r["split"]==a.split:grouped[r["video_ref"]].append(r)
    # Fixed seed; select one clip per episode first, then round-robin episodes. No text filtering.
    rng=random.Random(a.seed);episodes=sorted(grouped);rng.shuffle(episodes)
    for k in episodes:rng.shuffle(grouped[k])
    selected=[]
    for i in range(max(map(len,grouped.values()))):
        for k in episodes:
            if i<len(grouped[k]):selected.append(grouped[k][i])
            if len(selected)==a.limit:break
        if len(selected)==a.limit:break
    a.out.mkdir(parents=True,exist_ok=True)
    if a.cache is not None:a.cache.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        results=list(ex.map(lambda row:task(row,a.cache),selected))
    good=[r for r in results if "error" not in r]
    totals={k:sum(r[k] for r in good) for k in ("frames","frames_any_hand","frames_both_hands","frames_face","frames_shoulders","source_wrist_pairs","source_wrist_swap_closer")}
    report=dict(revision=data.SOURCE["lsat"]["revision"],split=a.split,requested=len(selected),decoded=len(good),episodes_by_split={k:len(v) for k,v in ep.items()},episode_overlap=overlap,pilot_episodes=len({r["video_ref"] for r in selected}),totals=totals,frame_count_matches=sum(r["frame_count_matches"] for r in good),fps_matches=sum(r["fps_matches"] for r in good),temporal_support_proxy=sum(r["temporal_support_proxy"] for r in good),rows=results,limitations="One pose person slot does not certify one real signer or correct lateral identity. Source confidence and coordinate convention differ from V6.2. No translation, sign labels, model training or inference evaluated. No media or pose tensors uploaded by CI.")
    (a.out/"lsat_pose_bridge_audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="rows"},ensure_ascii=False,indent=2))
    if len(good)!=len(selected):raise SystemExit(2)
if __name__=="__main__":main()
