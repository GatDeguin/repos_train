"""Frozen LSA64 replay preparation; default preflight never reads pose arrays.
Only one exact historical CAL cohort is admitted: signers 7/8, repetition 2.
No fitting, selection, calibration, camera acquisition, or TEST paths exist here.
"""
import os
os.environ.update(OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",MKL_NUM_THREADS="2")
import argparse,collections,hashlib,importlib.util,io,json,pathlib,sys,time,zipfile
import numpy as np

ROOT=pathlib.Path(__file__).resolve().parents[2]
HERE=pathlib.Path(__file__).resolve().parent
STABLE=ROOT/"extraction_recovery/stable_recovered/LSA64_V6_2"
EXP=ROOT/"extraction_recovery/experiment_recovered/lsa_v63_study"
T45=ROOT/"recovered/t46/t45"
BACKUP=ROOT/"recovered/prior/T44_respaldo_privado_extraccion_RGB.zip"
EXPZIP=ROOT/"extraction_recovery/materialized/LSA64_V6_2_experimento_RGB_128.zip"
MEMBER="github-actions-artifact-15565257420.zip"
IDS=[f"{c:03}_{s:03}_002" for c in range(1,65) for s in (7,8)]
MODES=("real","static","reverse","shuffle","mask_preserving_shuffle","no_geometry","blank")
PIN={
 "backup":"5fb836cade95a7e4b1f7b33e7987ec5dd51c686774458dc49b164b368c90e544",
 "panel":"eae839931cd720b9559949a2531b35dda30e6e91e65fd877a7b30440df9e2501",
 "experiment_zip":"d1f3f63f24da32b8c8a888b5bc7925c372a5ff49c7309fe29ff78b945bab5f04",
 "candidate":"afb5bece3daa1b20ce093af8862b227b8eba67e7da1fd91d59f0af3bac1e8045",
 "selection":"8cae1af03c0c5e09db7253709df4c477858ce4326bd05bbf0a19a3af2f278dda",
 "features.py":"17c8513425eec2524818d0a5e3a3c804bd988fbb120ec56b18f8d70402ec2bdb",
 "portable.py":"76ce9450023b26e10964eb37684606e83e87845b003790ce187bffc5864826fb",
 "evaluate.py":"51c371a9b6b77a4fb51b98704aadd865d129c0acf2885b478fbb92df6cd7c146",
 "core.py":"a8dd01dd57687c1257e14e54b0d7987378c63a6a5b937dd9c41a795781d810f8",
 "adapted.py":"7c6ba13d7682e5209d702ce5cab08d59bad2f6b16569a2a2d3973fc494ab20dc",
 "openhands_adapter.py":"56c51373130a8c66d51957b8aa0b8542b6eaa0782a49021c9fc67fd0ac10a6bf",
 "weights/lsa64_dpc.safetensors":"8a91c0d774de732400051f2eecd9055ca59c676c6f3e02eeb7ca5d2624292188",
 "weights/camera_adapted_svm.npz":"d91460d76995784dc521f6e63e6e76c9a268f0bdffc9341d5afae4640685ed64",
 "legacy_run":"9b559f0872ee6c8ef911d4c8df4a219d0f5f914a490e298681ba47a36ef9f116",
 "t44_features":"906458096224229807bd71eef2e0d5ebde06de1ccda264904ed9324b097b555c",
}
def sha(b): return hashlib.sha256(b).hexdigest()
def check_file(path,digest):
    if sha(path.read_bytes())!=digest: raise ValueError("Hash mismatch: "+str(path))
def import_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
def preflight():
    check_file(BACKUP,PIN["backup"]);check_file(EXPZIP,PIN["experiment_zip"])
    check_file(EXP/"candidate.npz",PIN["candidate"])
    for name in ("features.py","portable.py","evaluate.py","core.py","adapted.py","openhands_adapter.py","weights/lsa64_dpc.safetensors","weights/camera_adapted_svm.npz"):
        check_file(STABLE/name,PIN[name])
    check_file(EXP/"run.py",PIN["legacy_run"]);check_file(T45/"t44_features.py",PIN["t44_features"])
    frozen=json.loads((T45/"frozen.json").read_text())
    for name in ("relations_full","relations_prefix"):
        check_file(T45/(name+".npz"),frozen["weights"][name])
    # Read only the allowlisted inner archive's manifest, not any coordinate array.
    with zipfile.ZipFile(BACKUP) as z: panel=z.read(MEMBER)
    assert sha(panel)==PIN["panel"]
    with zipfile.ZipFile(io.BytesIO(panel)) as z: manifest=json.loads(z.read("manifest.json"))
    assert manifest["requested"]==IDS and manifest["requested_count"]==manifest["coverage"]==128
    assert manifest["split"]=="dev" and manifest["signers"]==[7,8] and manifest["repetition"]==2
    assert all(int(i[4:7]) in (7,8) and int(i[8:])==2 for i in manifest["rows"])
    with zipfile.ZipFile(EXPZIP) as z: selraw=z.read("lsa_v63_study/selection.json")
    assert sha(selraw)==PIN["selection"]
    sel=json.loads(selraw)
    assert sel["candidate_sha256"]==PIN["candidate"] and sel["selected"]["baseline_weight"]==.25
    return {"status":"prepared_no_inference","cohort":"historical_CAL_RGB_S7_8_R2","n":128,
            "ids_sha256":sha("\n".join(IDS).encode()),"input_panel_sha256":sha(panel),
            "pose_arrays_read":0,"test_opened":False,"fitting":False,"selection":False,
            "full_runtime_available":all(importlib.util.find_spec(m) is not None for m in ("torch","safetensors")),
            "local_numeric_runtime_available":all(importlib.util.find_spec(m) is not None for m in ("numpy","scipy","sklearn")),
            "archived_reference_not_current_reinference":{"V6.2":sel["baseline"]["new_dev"],
               "best_RGB_fusion":sel["selected"]["new_dev"]},
            "source_hashes":PIN,"T45_weights":frozen["weights"]},panel,manifest

def load_rows(panel,manifest):
    rows=[]
    with zipfile.ZipFile(io.BytesIO(panel)) as z:
        for i in IDS:
            assert int(i[4:7]) not in (9,10)
            record=manifest["rows"][i];raw=z.read(i+".npz")
            assert "error" not in record and sha(raw)==record["pose_sha256"]
            with np.load(io.BytesIO(raw),allow_pickle=False) as a: x=a["xy"];m=a["mask"]
            assert x.shape==(record["frames"],75,2) and m.shape==x.shape[:2] and m.dtype==bool
            assert np.isfinite(x).all() and np.all(x[~m]==0)
            rows.append((i,x,m,record))
    return rows

def view(rows,mode):
    result=[]
    for i,x,m,r in rows:
        seed=int(sha(i.encode())[:8],16);rng=np.random.default_rng(seed)
        if mode=="real":a,b=x,m
        elif mode=="static":a=np.repeat(x[len(x)//2:len(x)//2+1],len(x),0);b=np.repeat(m[len(x)//2:len(x)//2+1],len(x),0)
        elif mode=="reverse":a,b=x[::-1],m[::-1]
        elif mode=="shuffle":ix=rng.permutation(len(x));a,b=x[ix],m[ix]
        elif mode=="blank":a,b=np.zeros_like(x),np.zeros_like(m)
        elif mode=="no_geometry":a,b=np.zeros_like(x),m
        elif mode=="mask_preserving_shuffle":
            groups=collections.defaultdict(list)
            for j,mask in enumerate(m):groups[mask.tobytes()].append(j)
            a=x.copy();b=m
            for g in groups.values():a[g]=x[rng.permutation(g)]
            assert np.array_equal(b,m)
        else:raise ValueError(mode)
        result.append((i,a,b,r))
    return result

def feature_blocks(rows,fmod):
    samples=[fmod.sample(x,m) for _,x,m,_ in rows]
    ff=[];valid=[]
    for row,(x,m) in zip(rows,samples):
        blocks,_=fmod.blocks(x,m);ok=blocks is not None and len(row[1])>=12
        valid.append(ok)
        ff.append(blocks if blocks is not None else [np.zeros(n,np.float32) for n in (308,1040,714,375)])
    return [np.stack([f[k] for f in ff]).astype(np.float32) for k in range(4)],np.array(valid,bool)

def ranked(rows,scores,valid):
    order=np.argsort(-scores,axis=1,kind="stable")+1
    return [{"id":i,"expected":int(i[:3]),"signer":int(i[4:7]),
             "top5":order[k,:5].tolist() if valid[k] else []} for k,(i,*_) in enumerate(rows)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--execute",action="store_true",help="Run only the exact frozen CAL128 cohort; default is preflight.")
    p.add_argument("--profile",choices=["complete","numeric_components"],default="complete")
    p.add_argument("--output",type=pathlib.Path,default=HERE/"output")
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    pre,panel,manifest=preflight()
    (args.output/"preflight.json").write_text(json.dumps(pre,indent=2))
    if not args.execute:
        print(json.dumps(pre,indent=2));return
    if args.profile=="complete" and not pre["full_runtime_available"]:
        raise RuntimeError("Complete V6.2 and selected fusion require original Torch DPC. No substitution; numeric_components labels SVM branches explicitly.")
    sys.path.insert(0,str(STABLE))
    fmod=import_file("features",STABLE/"features.py");sys.modules["features"]=fmod
    portable=import_file("portable",STABLE/"portable.py")
    ev=import_file("frozen_evaluation",STABLE/"evaluate.py")
    os.environ["T44_OUTPUT"]=str(args.output/"feature_import_only")
    feat=import_file("t44_frozen_features",T45/"t44_features.py")
    models={name:{k:a[k] for k in a.files} for name in ("relations_full","relations_prefix")
            for a in [np.load(T45/(name+".npz"),allow_pickle=False)]}
    old_svm=portable.Candidate(STABLE/"weights/camera_adapted_svm.npz")
    candidate=portable.Candidate(EXP/"candidate.npz")
    legacy=model=None
    if args.profile=="complete":
        sys.path.insert(0,str(EXP))
        legacy=import_file("legacy_rgb_run",EXP/"run.py")
        model=legacy.AdaptedRecognizer()
    rows=load_rows(panel,manifest)
    output={"protocol":pre,"profile":args.profile,"models":{},"no_promotion":True,
            "execution":{"pose_arrays_read":len(rows),"cohort":"historical_CAL_RGB_S7_8_R2","test_pose_arrays_read":0},
            "scope":"Frozen models on historical reused CAL128. No training, no selection, no TEST, no fresh signer claim.",
            "measurement":"Pose-feature/classifier compute only; excludes RGB extraction, camera, display and translation.",
            "T45_gate":"Original frozen any-hand support, without post hoc geometry repair.",
            "limitations":["V6.2/experimental RGB trained signers1-6; T45 trained1-4 and selected5; not matched training.",
                           "Numeric SVM components are NOT complete V6.2 or selected best RGB fusion.",
                           "No T46 early-emission comparison: this is full-clip classification.",
                           "Control corruption reports label retention, not automatic semantic invalidity."]}
    for mode in MODES:
        transformed=view(rows,mode);start=time.perf_counter();fs,valid=feature_blocks(transformed,fmod)
        feature_sec=time.perf_counter()-start;predictions={}
        if args.profile=="complete":
            start=time.perf_counter();base,bv=legacy.baseline(transformed,fs,valid,model)
            elapsed=time.perf_counter()-start
            predictions["V6.2"]=(base,bv,elapsed+feature_sec)
            start=time.perf_counter();new=legacy.normalize(candidate.score_blocks(fs))
            scores,cv=legacy.mix(new,valid,base,bv,.25)
            predictions["best_RGB_fusion"]=(scores,cv,time.perf_counter()-start+elapsed+feature_sec)
        else:
            for name,net in (("V6.2_adapted_SVM_component_only",old_svm),("best_RGB_SVM_component_only",candidate)):
                start=time.perf_counter();scores=net.score_blocks(fs)
                predictions[name]=(scores,valid,time.perf_counter()-start+feature_sec)
        start=time.perf_counter()
        X=np.array([feat.features(x,m,"relations") for _,x,m,_ in transformed],np.float32)
        valid45=np.array([m[:,33:75].any() for _,x,m,_ in transformed],bool)
        feature45=time.perf_counter()-start
        for name,w in models.items():
            start=time.perf_counter()
            # Match T45 sklearn StandardScaler.transform's float32 in-place arithmetic.
            Z=X.copy();Z-=w["mean"];Z/=w["scale"]
            scores=Z@w["coef"]+w["intercept"]
            predictions["T45_"+name]=(scores,valid45,time.perf_counter()-start+feature45)
        for name,(scores,v,seconds) in predictions.items():
            rr=ranked(transformed,scores,v)
            result=ev.classification(rr)
            result["batch_seconds_features_and_inference"]=seconds
            result["batch_amortized_ms_per_clip"]=seconds*1000/len(rows)
            result["rows"]=rr
            output["models"].setdefault(name,{})[mode]=result
            print(json.dumps({"mode":mode,"model":name,**result["global"]}),flush=True)
        (args.output/"replay.json").write_text(json.dumps(output,indent=2,allow_nan=False))
    # One per-clip timing pass on the already evaluated original CAL cohort.
    # This measures observed wall time of feature construction + classifier;
    # no RGB decoding, landmark extraction, camera or display is included.
    latency={}
    if args.profile=="numeric_components":
        for name,net in (("V6.2_adapted_SVM_component_only",old_svm),("best_RGB_SVM_component_only",candidate)):
            values=[]
            for row in rows:
                start=time.perf_counter();ff,v=feature_blocks([row],fmod);net.score_blocks(ff)
                values.append((time.perf_counter()-start)*1000)
            latency[name]={"n":len(values),"median_ms":float(np.median(values)),"p95_ms":float(np.quantile(values,.95)),"samples_ms":values}
    for name,w in models.items():
        values=[]
        for i,x,m,r in rows:
            start=time.perf_counter();xx=np.asarray(feat.features(x,m,"relations"),np.float32)[None,:]
            xx-=w["mean"];xx/=w["scale"];scores=xx@w["coef"]+w["intercept"]
            values.append((time.perf_counter()-start)*1000)
        latency["T45_"+name]={"n":len(values),"median_ms":float(np.median(values)),"p95_ms":float(np.quantile(values,.95)),"samples_ms":values}
    output["per_clip_feature_classifier_latency"]=latency
    try:
        import resource
        output["process_peak_rss_KiB"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except ImportError:output["process_peak_rss_KiB"]=None
    output["pose_receipts"]={i:r["pose_sha256"] for i,x,m,r in rows}
    output["script_sha256"]=sha(pathlib.Path(__file__).read_bytes())
    (args.output/"replay.json").write_text(json.dumps(output,indent=2,allow_nan=False))
if __name__=="__main__":main()

