"""T68: causal masked future displacement pretraining. Research only."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

K=104; L=12; H=(1,2,4,8); WIDTH=48; FD=6*K; EPS=1e-6


def sample(x,m,fps,hz=16):
    """Past-only sampling on a physical grid. No end-of-clip normalization."""
    x=np.asarray(x,dtype=np.float32);m=np.asarray(m,dtype=bool)
    if x.shape!=(len(m),K,2) or m.shape!=(len(x),K) or not len(x) or not np.isfinite(fps) or fps<=0:
        raise ValueError('source layout/clock')
    if not np.isfinite(x[m]).all():raise ValueError('nonfinite visible point')
    ix=np.unique(np.floor(np.arange(int(np.floor((len(x)-1)*hz/fps+1e-9))+1)*fps/hz+1e-9).astype(int))
    return np.where(m[ix,...,None],x[ix],0.),m[ix],ix.astype(np.float32)/fps


def windows(x,m,t,anchors):
    ids=np.asarray(anchors,dtype=int)[:,None]+np.arange(1-L,1)
    if len(ids)==0 or ids.min()<0 or ids.max()>=len(x):raise ValueError('invalid anchor')
    return x[ids],m[ids],t[ids]


def future(x,m,t,anchors):
    a=np.asarray(anchors,dtype=int);xs=[];ms=[];cv=[]
    for h in H:
        if (a+h>=len(x)).any():raise ValueError('future not present')
        valid=np.stack([m[a+j,33:75] for j in range(h+1)]).all(0)
        d=x[a+h,33:75]-x[a,33:75]
        prev=m[a-1,33:75]&m[a,33:75]
        dt=(t[a]-t[a-1]).clip(1e-6)
        v=(x[a,33:75]-x[a-1,33:75])/dt[:,None,None]
        cv.append(np.where((valid&prev)[...,None],v*(t[a+h]-t[a])[:,None,None],0.))
        xs.append(np.where(valid[...,None],d,0.));ms.append(valid)
    return np.stack(xs,1).astype(np.float32),np.stack(ms,1),np.stack(cv,1).astype(np.float32)


def input_view(x,m,kind,seed=0):
    q=x.copy()
    if kind=='original':return q
    if kind=='zero':return np.zeros_like(q)
    if kind=='static':
        mean=(q*m[...,None]).sum(1)/m.sum(1).clip(1)[...,None]
        return np.where(m[...,None],mean[:,None],0.).astype(q.dtype)
    if kind not in ('shuffle','reverse'):raise ValueError('kind')
    rng=np.random.default_rng(seed)
    for i in range(len(q)):
        # Coherent frame permutations within identical mask strata.
        groups={}
        for j,key in enumerate(np.packbits(m[i],axis=1)):
            groups.setdefault(key.tobytes(),[]).append(j)
        for g in groups.values():
            ids=np.asarray(g);p=ids[::-1] if kind=='reverse' else rng.permutation(ids)
            q[i,ids]=x[i,p]
    return q


def tensor_features(x,m,t):
    if x.shape[1:]!=(L,K,2) or m.shape!=x.shape[:-1] or t.shape!=x.shape[:2]:raise ValueError('window layout')
    x=torch.where(m[...,None],x,0.)
    dt=t[:,1:]-t[:,:-1]
    if not torch.isfinite(x).all() or not (dt>0).all():raise ValueError('window clock or geometry')
    ok=m[:,1:]&m[:,:-1]&(dt[...,None]<=.15)
    v=((x[:,1:]-x[:,:-1])/dt[...,None,None]).clamp(-20,20)
    v=torch.cat((torch.zeros_like(x[:,:1]),torch.where(ok[...,None],v,0.)),1)
    vm=torch.cat((torch.zeros_like(m[:,:1]),ok),1)
    return torch.cat((x.flatten(2),m.float(),v.flatten(2),vm.float()),-1)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__();self.inp=nn.Linear(FD,WIDTH);self.gru=nn.GRU(WIDTH,WIDTH,batch_first=True)
        self.out=nn.Linear(WIDTH,len(H)*42*2,bias=False)
    def encode(self,x,m,t):
        z,_=self.gru(F.gelu(self.inp(tensor_features(x,m,t))))
        return z[:,-1]
    def embedding(self,x,m,t,mode='visual'):
        null=self.encode(torch.zeros_like(x),m,t)
        if mode=='nuisance':return null
        if mode!='visual':raise ValueError('mode')
        return self.encode(x,m,t)-null
    def forward(self,x,m,t,mode='visual'):
        return self.out(self.embedding(x,m,t,mode)).reshape(-1,len(H),42,2)


def admitted(m):
    def hand(w):return m[...,w]&(m[...,w:w+21].sum(-1)>=5)
    return (hand(33)|hand(54))[:,-1]


def masked_loss(pred,y,mask):
    if pred.shape!=y.shape or mask.shape!=y.shape[:-1]:raise ValueError('target layout')
    return ((pred-y).abs()*mask[...,None]).sum()/(2*mask.sum()).clamp_min(1)


def smoke():
    torch.set_num_threads(1);torch.manual_seed(681203);rng=np.random.default_rng(681203)
    x=rng.normal(0,.1,(72,K,2)).astype('float32');m=np.ones((72,K),bool);m[10:13,37]=False
    x[~m]=0
    s,sm,t=sample(x,m,30.);ss,ms,ts=sample(x[:50],m[:50],30.)
    assert np.array_equal(s[:len(ss)],ss) and np.array_equal(sm[:len(ms)],ms) and np.array_equal(t[:len(ts)],ts)
    a=np.arange(L-1,len(s)-max(H));xx,mm,tt=windows(s,sm,t,a)
    y,ym,cv=future(s,sm,t,a);assert y.shape==(len(a),len(H),42,2) and ym.any()
    assert not ym[~ym].any() and np.isfinite(cv).all()
    assert np.array_equal(input_view(xx,mm,'shuffle',3)[~mm],xx[~mm])
    net=Predictor();xt=torch.from_numpy(xx);mt=torch.from_numpy(mm);qt=torch.from_numpy(tt)
    loss=masked_loss(net(xt,mt,qt),torch.from_numpy(y),torch.from_numpy(ym));loss.backward()
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    with torch.no_grad():
        z=net(torch.zeros_like(xt),mt,qt);assert not z.any()
        h=xt.clone();h[~mt]=float('nan');assert torch.equal(net(h,mt,qt),net(xt,mt,qt))
    # Learn a known constant translation fixture; target is future displacement, no text.
    n=32;tt=torch.arange(L,dtype=torch.float32)[None].expand(n,-1)/16
    sign=torch.tensor([-1.,1.]).repeat(n//2)
    xx=torch.zeros(n,L,K,2);xx[:,:,33:75,0]=sign[:,None,None]*tt[:,:,None]
    mm=torch.ones(n,L,K,dtype=torch.bool);yy=torch.zeros(n,len(H),42,2)
    yy[:,:,:,0]=sign[:,None,None]*torch.tensor(H)[None,:,None]/16
    mask=torch.ones_like(yy[...,0],dtype=torch.bool);net=Predictor();opt=torch.optim.AdamW(net.parameters(),lr=.003)
    initial=float(masked_loss(net(xx,mm,tt),yy,mask).detach())
    for _ in range(60):
        loss=masked_loss(net(xx,mm,tt),yy,mask);opt.zero_grad();loss.backward();opt.step()
    final=float(masked_loss(net(xx,mm,tt),yy,mask).detach())
    assert final<initial*.5
    return {'scope':'synthetic software and optimization smoke; no real LSA result','initial_mae':initial,'final_mae':final,'steps':60,'parameters':sum(p.numel() for p in net.parameters()),'torch':torch.__version__,'numpy':np.__version__}


if __name__=='__main__':
    import json
    print(json.dumps(smoke(),indent=2))
