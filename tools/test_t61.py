import hashlib,json,platform,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from t55_causal_atlas import Atlas
from t61_unit_readout import UnitReadout

torch.set_num_threads(1)
torch.manual_seed(610203)
torch.use_deterministic_algorithms(True)
checks=0
def check(x):
    global checks
    assert bool(x); checks+=1

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def fixture(n,seed):
    # Synthetic order task: same two events, equal counts, variable timing/noise;
    # nuisance features have independent randomness. No real LSA or text.
    rng=np.random.default_rng(seed); x=[]; y=[]
    for i in range(n):
        label=i%2; length=int(rng.integers(3,10)); a=np.r_[np.zeros(length),np.ones(length)]
        if label:a=a[::-1]
        geom=np.stack([1-2*a,2*a-1],axis=1)+rng.normal(0,.12,(len(a),2))
        feat=np.c_[geom,rng.normal(0,1,(len(a),2))].astype('float32')
        x.append(torch.tensor(feat)); y.append(label)
    padded=nn.utils.rnn.pad_sequence(x,batch_first=True)
    v=torch.arange(padded.shape[1])[None,:]<torch.tensor([len(t) for t in x])[:,None]
    return padded,v,torch.tensor(y)

# 1: Verify exact bypass on original T55/T60 architecture.
net=Atlas(features=4,width=8,units=4,dilations=(1,2));head=nn.Linear(12,2)
with torch.no_grad():
    net.codebook.zero_();head.weight[:,:4].zero_()
x,v,y=fixture(32,100)
a=head(net(x,v)[0]['pooled']);loss=F.cross_entropy(a,y);loss.backward()
grad=float(net.unit.weight.grad.abs().max());check(grad==0)
with torch.no_grad():
    net.unit.weight.normal_();net.unit.bias.normal_();b=head(net(x,v)[0]['pooled'])
max_change=float((a-b).detach().abs().max());check(max_change==0)
# Fit context-only predictor with units held constant. Head only sees context mean.
net=Atlas(features=4,width=8,units=4,dilations=(1,2));head=nn.Linear(8,2)
with torch.no_grad():net.unit.weight.zero_();net.unit.bias.zero_();net.codebook.zero_()
net.unit.requires_grad_(False);net.codebook.requires_grad_(False)
opt=torch.optim.Adam(list(net.parameters())+list(head.parameters()),lr=.012)
fit=fixture(192,1000);val=fixture(128,2000)
for ep in range(30):
    for ids in torch.randperm(len(fit[2])).split(32):
        xx,vv,yy=(t[ids] for t in fit);o,_=net(xx,vv)
        logits=head(o['pooled'][:,4:]);loss=F.cross_entropy(logits,yy)
        opt.zero_grad();loss.backward();opt.step()
with torch.no_grad():
    o,_=net(val[0],val[1]);bypass_correct=int((head(o['pooled'][:,4:]).argmax(-1)==val[2]).sum());uniform_err=float((o['units'][val[1]]-.25).abs().max())
check(uniform_err==0)

# 2: New readout, exact order fixture and continuity.
r=UnitReadout(4)
p=F.one_hot(torch.tensor([[0,0,1,1],[1,1,0,0]]),4).float();valid=torch.ones(2,4,dtype=torch.bool)
o,state=r(p,valid,valid,valid)
check(torch.equal(o['hist'][0],o['hist'][1]));check(not torch.equal(o['directed'][0],o['directed'][1]))
check(abs(float(o['directed'][0,0,1])-1/3)<1e-6);check(o['directed'][1,0,1]==0)
for cut in range(1,4):
    _,s=r(p[:,:cut],valid[:,:cut],valid[:,:cut],valid[:,:cut]);z,s=r(p[:,cut:],valid[:,cut:],valid[:,cut:],valid[:,cut:],s)
    for k in o:check(torch.equal(o[k],z[k]))
obs=valid.clone();obs[:,1]=False
z,s=r(p,valid,obs,valid);check(torch.equal(s[3],torch.ones(2,1)))
check(z['directed'][0,0,1]==0)
continuity=valid.clone();continuity[:,2]=False
z,s=r(p,valid,valid,continuity);check(torch.equal(s[3],torch.full((2,1),2.)));check(z['directed'][0,0,1]==0)
# Padding doesn't mutate state; absent geometry can explicitly abstain.
none=torch.zeros(2,2,dtype=torch.bool);nan=torch.full((2,2,4),float('nan'))
zz,ss=r(nan,none,none,none,state)
for a,b in zip(state,ss):check(torch.equal(a,b))
z,_=r(nan,~none,none,none);check(not z['has_observation'].any());check(not z['has_transition'].any())
# Verify arbitrary chunk equivalence on soft probabilities and heterogeneous lengths.
err=0.;gen=torch.Generator().manual_seed(61)
for t in (2,7,19,50):
    for repeat in range(12):
        p=torch.rand(3,t,4,generator=gen).softmax(-1)
        n=torch.randint(0,t+1,(3,),generator=gen);v=torch.arange(t)[None,:]<n[:,None]
        m=(torch.rand(3,t,generator=gen)>.2)&v;c=torch.rand(3,t,generator=gen)>.15
        full,_=r(p,v,m,c);cut=max(1,t//2)
        _,s=r(p[:,:cut],v[:,:cut],m[:,:cut],c[:,:cut]);ch,_=r(p[:,cut:],v[:,cut:],m[:,cut:],c[:,cut:],s)
        for k in ('hist','directed'):
            e=float((full[k]-ch[k]).abs().max());err=max(err,e);check(e<2e-6)
        for k in ('has_observation','has_transition'):check(torch.equal(full[k],ch[k]))
# First-order counts are not complete sequence identity: AABAB and ABAAB collide.
col=F.one_hot(torch.tensor([[0,0,1,0,1],[0,1,0,0,1]]),4).float()
cv=torch.ones(2,5,dtype=torch.bool);co,_=r(col,cv,cv,cv)
check(torch.equal(co['hist'][0],co['hist'][1]));check(torch.equal(co['directed'][0],co['directed'][1]))
# No future information changes an already emitted prefix; test gradients to unit logits.
prefix=torch.randn(2,5,4,requires_grad=True);prob=prefix.softmax(-1)
pr,_=r(prob,cv,cv,cv);(pr['directed'][:,0,1].sum()).backward()
check(prefix.grad.isfinite().all());check(prefix.grad.abs().sum()>0)
# 3: Learn from identical synthetic fit data. Frame-only encoder; no recurrent bypass.
# Histogram comparator has identical head input dimensions, zeros in transition channels.
# Pair both orientations with identical noisy observations, so histogram cannot distinguish.
def paired(n,seed):
    x,v,y=fixture(n,seed); rev=x.clone()
    for i in range(n):
        l=int(v[i].sum());rev[i,:l]=x[i,:l].flip(0)
    return torch.cat([x,rev]),torch.cat([v,v]),torch.cat([y,1-y])
train=paired(128,3000);test=paired(128,4000)
results={}
for mode in ('hist','directed'):
    scores=[]
    for seed in (6101,6102,6103):
        torch.manual_seed(seed);enc=nn.Linear(4,4);out=nn.Linear(20,2);opt=torch.optim.Adam(list(enc.parameters())+list(out.parameters()),lr=.025)
        def pred(x,v):
            o,_=r(enc(x).softmax(-1),v,v,v);t=o['directed'].flatten(1)
            return out(torch.cat([o['hist'],t if mode=='directed' else t*0],1))
        for ep in range(30):
            for i in torch.randperm(len(train[2])).split(32):
                loss=F.cross_entropy(pred(train[0][i],train[1][i]),train[2][i]);opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            logits=pred(test[0],test[1]);scores.append(int((logits.argmax(-1)==test[2]).sum()))
    results[mode]=scores
report={'scope':'synthetic software/learnability only; zero real LSA samples; no translation claims','checks':checks,'source_t55_sha256':sha('t55_causal_atlas.py'),'readout_sha256':sha('t61_unit_readout.py'),'test_sha256':sha('test_t61.py'),'torch':torch.__version__,'numpy':np.__version__,'python':platform.python_version(),'bypass':{'unit_gradient_max':grad,'logit_change_after_unit_perturbation':max_change,'context_only_correct':bypass_correct,'n':len(val[2]),'uniform_unit_error':uniform_err},'chunk_error_max':err,'first_order_collision':['AABAB','ABAAB'],'order_fixture':{'test_n':len(test[2]),'train_n':len(train[2]),'seeds':[6101,6102,6103],'correct':results},'state_bytes_fp32_k64_batch1':(64+1+64*64+1+64)*4+1,'limitations':['Synthetic pair reversal task, not sign recognition.','Adjacent-transition average cannot distinguish all higher-order sequences.','Observation and continuity flags need real certification; not provided by a frame mask alone.','No event training, no calibration, no physical camera or end-to-end latency.','Unit labels are permutation-invariant and not certified linguistic units.']}
Path('results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
