"""T48: oracle diagnostic for hard bounded frozen-language residual (T46).
No model fitting, poses, DEV or TEST; original FIT/CAL captions remain ephemeral.
"""
import hashlib, json, math, pathlib
import torch
from torch.nn import functional as F
from safetensors.torch import load_file
import sentencepiece as spm
import t42_reference as ref
from t42_reference import prev, old, data
P=pathlib.Path("t42_frozen")
CAPS=(0.,.5,1.,2.,4.,8.)
def emit(tag,obj): print(tag,json.dumps(obj,allow_nan=False,sort_keys=True),flush=True)
def oracle(z,t):
    target=z.gather(-1,t[...,None]).squeeze(-1)
    rivals=z.clone().scatter_(-1,t[...,None],-torch.inf)
    log_odds=torch.logsumexp(rivals,-1)-target
    rivals[...,ref.PAD]=-torch.inf
    rivals[...,ref.BOS]=-torch.inf
    return rivals.max(-1).values-target,log_odds
def smoke():
    z=torch.tensor([[0.,5.,1.,-2.,0.],[0.,3.,1.,-2.,0.],[0.,4.,-1.,-2.,0.]],dtype=torch.float64)
    # EOS is index 2; index 3 is a legal competitor as well.
    z=torch.tensor([[-9.,-9.,0.,5.,1.],[-9.,-9.,0.,3.,1.],[-9.,-9.,0.,4.,-1.]],dtype=torch.float64)
    t=torch.full((3,),2,dtype=torch.long);g,o=oracle(z,t)
    mask=F.one_hot(t,5).bool()
    assert torch.allclose(F.softplus(o-4),F.cross_entropy(z+torch.where(mask,2.,-2.),t,reduction="none"))
    assert g.tolist()==[5.,3.,4.] and (g>=4).tolist()==[True,False,True]
    emit("T48_SMOKE",{"oracle_nll":True,"finite_tanh_boundary":True,"special_token_mask":True})
@torch.inference_mode()
def evaluate(net,sp,ids,rows):
    caps={str(c):{"impossible_tokens":0,"impossible_first":0,"impossible_eos":0,"impossible_sequences":0,"oracle_nll_sum":0.} for c in CAPS}
    n=0;seq=0;reference_words=0;gap_values=[];prior_loss=0.
    for i in range(0,len(ids),24):
        ii=ids[i:i+24]
        ys={k:ref.tokens(sp,ref.clean(rows[k]["text"])) for k in ii}
        x,m,y=ref.batch({},ys,ii,mode="language")
        z=net(x,m,y[:,:-1]).double();t=y[:,1:];valid=t!=ref.PAD
        assert (t[valid]!=ref.BOS).all() and torch.isfinite(z).all()
        g,o=oracle(z,t)
        n+=int(valid.sum());seq+=len(ii);reference_words+=sum(len(ref.clean(rows[k]["text"]).split()) for k in ii)
        prior_loss+=float(F.softplus(o)[valid].sum());gap_values.extend(g[valid].tolist())
        for cap in CAPS:
            a=caps[str(cap)]
            # cap=0 is fixed logits; ties are separately counted. For cap>0, tanh is open interval.
            blocked=((g>0) if cap==0 else (g>=2*cap))&valid
            a["impossible_tokens"]+=int(blocked.sum())
            a["impossible_first"]+=int(blocked[:,0].sum())
            a["impossible_eos"]+=int((blocked&(t==ref.EOS)).sum())
            a["impossible_sequences"]+=int(blocked.any(1).sum())
            a["oracle_nll_sum"]+=float(F.softplus(o-2*cap)[valid].sum())
    for a in caps.values():a["oracle_token_nll_infimum"]=a.pop("oracle_nll_sum")/n
    gg=torch.tensor(gap_values,dtype=torch.float64)
    return {"clips":seq,"target_tokens_including_eos":n,"reference_words":reference_words,"prior_token_nll":prior_loss/n,"gap_quantiles":torch.quantile(gg,torch.tensor([0.,.25,.5,.75,.9,.99,1.],dtype=torch.float64)).tolist(),"prior_exact_ties":int((gg==0).sum()),"caps":caps}
def main():
    torch.set_num_threads(3);torch.use_deterministic_algorithms(True);smoke()
    manifest=ref.read(P/"SHA256SUMS.json")
    for name in ("frozen.json","protocol.json","text.model","language.safetensors","fit_acquisition.json","cal_acquisition.json"):
        assert ref.sha(P/name)==manifest[name]
    frozen=ref.read(P/"frozen.json");protocol=ref.read(P/"protocol.json")
    assert ref.sha(P/"protocol.json")==frozen["protocol_sha256"] and ref.sha(P/"text.model")==frozen["tokenizer_sha256"]
    sp=spm.SentencePieceProcessor(model_file=str(P/"text.model"));net=ref.Net(sp.vocab_size(),"language")
    net.load_state_dict(load_file(str(P/"language.safetensors")),strict=True);net.eval().requires_grad_(False)
    expected={s:{r["id"]:r for r in ref.read(P/(s+"_acquisition.json")) if r["status"]=="admitted"} for s in ("fit","cal")}
    assert [len(expected[s]) for s in ("fit","cal")]==[1023,144]
    assert not(set(expected["fit"])&set(expected["cal"]))
    assert not({r["episode"] for r in expected["fit"].values()}&{r["episode"] for r in expected["cal"].values()})
    raw=prev.DOWNLOADS.get(data.SOURCE["lsat"]["annotations"],24*1024*1024)
    assert hashlib.sha256(raw).hexdigest()==old.ANNOT_SHA==protocol["annotation_sha256"]
    wanted=set(expected["fit"])|set(expected["cal"])
    rows={r["id"]:q for r in data.read_t(raw) if r["split"]=="train" and r["id"] in wanted and (q:=old.eligible(r)) is not None}
    assert set(rows)==wanted
    emit("T48_PROTOCOL",{"caps":CAPS,"fit":1023,"cal":144,"source_revision":protocol["source_revision"],"annotation_sha256":old.ANNOT_SHA,"parent_lm_sha256":manifest["language.safetensors"],"no_poses":True,"dev_used":False,"test_used":False,"training":False,"scope":"necessary condition for exact greedy token sequence with arbitrary bounded independent residual; not an attainable model performance or a semantic metric"})
    for s in ("fit","cal"):emit("T48_RESULT",{"split":s,**evaluate(net,sp,sorted(expected[s]),rows)})
    assert ref.sha(P/"language.safetensors")==manifest["language.safetensors"]
    emit("T48_COMPLETE",{"fit":1023,"cal":144,"training":False,"weights_changed":False,"dev_used":False,"test_used":False})
if __name__=="__main__":main()
