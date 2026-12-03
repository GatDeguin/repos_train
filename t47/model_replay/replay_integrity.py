"""Apply the exact, already-frozen T46 input integrity function to T47 stored rankings.
This is a full-clip admission replay, not the T46 fixed-clock emission gate.
"""
import ast,copy,hashlib,json,pathlib,time,zipfile
import numpy as np
import replay_cal128 as replay
HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OLDZIP=ROOT/"recovered/SLT_LSA_T46_emision_y_auditoria.zip"
assert replay.sha(OLDZIP.read_bytes())=="058fc943c0513e091983477064b97d8fa6ef9abc1c286c61e1b9534784aaddc0"
with zipfile.ZipFile(OLDZIP) as z: source=z.read("t46/geometry_repair.py")
assert replay.sha(source)=="eb40435ea9333a3ee4c3acab16e63ebf3aca86eb738bf67ccd1f634f44170a62"
tree=ast.parse(source)
function=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=="usable_hand_frames")
module=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
namespace={"np":np}
exec(compile(module,"frozen_t46_geometry_contract.py","exec"),namespace)
usable=namespace["usable_hand_frames"]
pre,panel,manifest=replay.preflight()
rows=replay.load_rows(panel,manifest)
result=json.loads((HERE/"output/replay.json").read_text())
evaluation=replay.import_file("eval_frozen_repair",replay.STABLE/"evaluate.py")
out={"scope":"Exact previously-frozen T46 geometric integrity on historical CAL128 full clips. Not fixed-clock emission, no new threshold, no fitting, no TEST.",
     "frozen_function_sha256":replay.sha(source),"T46_zip_sha256":replay.sha(OLDZIP.read_bytes()),
     "original_replay_sha256":replay.sha((HERE/"output/replay.json").read_bytes()),
     "cohort":pre["cohort"],"n":128,"results":{},"gate_latency_real_ms":[]}
all_support={}
for mode in replay.MODES:
    support={}
    for i,x,m,r in replay.view(rows,mode):
        start=time.perf_counter();good=bool(usable(x,m).any());elapsed=(time.perf_counter()-start)*1000
        if mode=="real":out["gate_latency_real_ms"].append(elapsed)
        support[i]=good
    all_support[mode]=support
for name in ("T45_relations_full","T45_relations_prefix"):
    out["results"][name]={}
    for mode,r in result["models"][name].items():
        after=copy.deepcopy(r["rows"]);changed=[]
        for row in after:
            if not all_support[mode][row["id"]]:
                if row["top5"]:changed.append(row["id"])
                row["top5"]=[]
        rr=evaluation.classification(after);rr["rows"]=after
        out["results"][name][mode]={"before":r["global"],"after":rr,"changed_decisions":len(changed),"changed_ids":changed}
    assert out["results"][name]["real"]["changed_decisions"]==0
    assert out["results"][name]["no_geometry"]["after"]["global"]["classified"]==0
    assert out["results"][name]["blank"]["after"]["global"]["classified"]==0
out["gate_latency_real_summary"]={"n":128,"median_ms":float(np.median(out["gate_latency_real_ms"])),"p95_ms":float(np.quantile(out["gate_latency_real_ms"],.95)),
     "scope":"Integrity check alone. Classifier+feature latency remains separately reported in original replay; do not add marginal quantiles."}
out["source_ranks_reused"]=True
out["no_adjustment"]=True
out["test_opened"]=False
out["script_sha256"]=replay.sha(pathlib.Path(__file__).read_bytes())
(HERE/"output/integrity_replay.json").write_text(json.dumps(out,indent=2,allow_nan=False))
print(json.dumps({"models":{n:{m:{"before_emitted":x["before"]["classified"],"after_emitted":x["after"]["global"]["classified"],"after_correct":x["after"]["global"]["top1_count"],"changed":x["changed_decisions"]} for m,x in views.items()} for n,views in out["results"].items()},"gate_latency_real_summary":out["gate_latency_real_summary"]},indent=2))

