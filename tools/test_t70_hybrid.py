"""A falsifiable synthetic residual-learning contract; no LSA evaluation."""
import json
import numpy as np
import torch
import t70_kinematics as k
from t68_core import Predictor, masked_loss


def fixture(n,seed):
    rng=np.random.default_rng(seed)
    t=np.broadcast_to(np.arange(12,dtype=np.float32)/16,(n,12)).copy()
    # Equal kinematics in expectation for the two future regimes. Only a
    # static nonmanual context coordinate distinguishes them.
    cue=np.tile(np.array([-1.,1.],np.float32),n//2);rng.shuffle(cue)
    origin=rng.normal(0,.09,(n,104,2)).astype(np.float32)
    v=rng.uniform(-.018,.018,(n,1,104,2)).astype(np.float32)
    x=origin[:,None]+v*np.arange(12,dtype=np.float32)[None,:,None,None]
    x[:,:,0,0]=cue[:,None]*.5
    m=np.ones(x.shape[:-1],bool)
    h=np.array(k.H,dtype=np.float32)[None,:,None,None]
    y=np.broadcast_to(v[:,:,33:75]*h,(n,4,42,2)).copy()
    y[...,0]+=cue[:,None,None]*np.array(k.H,dtype=np.float32)[None,:,None]*.02
    return x,m,t,y,np.ones(y.shape[:-1],bool)


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    fit=fixture(128,701);hold=fixture(64,702)
    km=k.fit(*fit);base=k.predict(km,*fit[:3],'multilag');hv=k.predict(km,*hold[:3],'multilag')
    a,m,t,y,mask=map(torch.from_numpy,fit);ha,hm,ht,hy,hmask=map(torch.from_numpy,hold)
    bb=torch.from_numpy(base);hb=torch.from_numpy(hv)
    baseline=float(masked_loss(hb,hy,hmask))
    results=[]
    for seed in (701203,701204):
        torch.manual_seed(seed);net=Predictor();net.out.weight.data.zero_()
        with torch.no_grad():
            initial=net(ha,hm,ht)+hb
            assert torch.equal(initial,hb)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.004)
        rng=np.random.default_rng(seed)
        for epoch in range(10):
            for ix in np.array_split(rng.permutation(len(a)),4):
                pred=net(a[ix],m[ix],t[ix])+bb[ix]
                loss=masked_loss(pred,y[ix],mask[ix]);opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            pred=net(ha,hm,ht)+hb
            final=float(masked_loss(pred,hy,hmask))
            assert not net(torch.zeros_like(ha),hm,ht).any()
            assert torch.isfinite(pred).all()
        results.append({'seed':seed,'fit_steps':40,'baseline_mae':baseline,'hybrid_mae':final,'reduction':1-final/baseline})
    r={'scope':'synthetic fixture deliberately contains a context cue unavailable to the kinematic baseline; tests capacity, not linguistic or real-motion generalization','fit_examples':128,'holdout_examples':64,'results':results}
    print(json.dumps(r,indent=2))


if __name__=='__main__':main()
