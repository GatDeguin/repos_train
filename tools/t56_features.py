"""Python port of T54, research only. Input: 104 planar landmarks, explicit masks.
No end-of-clip time, no invented observations. Raw/nuisance retain identical layout.
"""
import math
import numpy as np

K=104

def edges():
    e=[]
    for w in (33,54):
        e.extend((w+j,w+(j-1 if (j-1)%4 else 0)) for j in range(1,21))
        tips=[w+j for j in (4,8,12,16,20)]
        e.extend((a,b) for i,a in enumerate(tips) for b in tips[i+1:])
        e.extend((j,0) for j in tips)
        e.extend((w,j) for j in (0,11,12))
    e.append((33,54))
    e.extend((33+j,54+j) for j in (4,8,12,16,20))
    return np.asarray(e,dtype=np.int64)

E=edges(); FD=6*K+3*len(E)+3

class Features:
    def __init__(self,hz=16,mode='relation',max_native_gap=.075,max_sample_gap=.15):
        if mode not in ('relation','raw','nuisance') or not all(math.isfinite(v) and v>0 for v in (hz,max_native_gap,max_sample_gap)):
            raise ValueError('invalid configuration')
        self.hz,self.mode=hz,mode
        self.max_native_gap,self.max_sample_gap=max_native_gap,max_sample_gap
        self.start=self.last_native=self.last_sample=None
        self.next=0; self.gap=False
        self.interval=np.ones(K,dtype=bool)
        self.prev=self.prev_mask=None

    def push(self,t,x,m,broken=None,global_break=False):
        x=np.asarray(x); m=np.asarray(m)
        b=np.zeros(K,dtype=bool) if broken is None else np.asarray(broken)
        if not math.isfinite(t) or (self.last_native is not None and t<=self.last_native) or x.shape!=(K,2) or m.shape!=(K,) or b.shape!=(K,):
            raise ValueError('invalid frame')
        if not np.isin(m,(0,1)).all() or not np.isin(b,(0,1)).all():
            raise ValueError('invalid mask')
        m=m.astype(bool); b=b.astype(bool)
        if not np.isfinite(x[m]).all(): raise ValueError('nonfinite observation')
        if self.start is None: self.start=t
        if global_break or (self.last_native is not None and t-self.last_native>self.max_native_gap+1e-9): self.gap=True
        self.last_native=t; self.interval &= m & ~b
        elapsed=t-self.start
        if elapsed*self.hz+1e-9<self.next: return None
        self.next=math.floor(elapsed*self.hz+1e-9)+1
        pos=np.zeros((K,2),np.float32)
        if self.mode!='nuisance': pos[m]=x[m]
        dt=0. if self.last_sample is None else t-self.last_sample
        continuous=self.last_sample is not None and not self.gap and dt<=self.max_sample_gap+1e-9
        v=np.zeros_like(pos); dm=np.zeros(K,bool)
        if continuous:
            dm=self.prev_mask & m & self.interval
            v[dm]=np.clip((pos[dm].astype(np.float64)-self.prev[dm].astype(np.float64))/dt,-20,20)
        a,c=E.T; pm=m[a]&m[c]
        rel=np.zeros((len(E),2),np.float32)
        rel[pm]=pos[a[pm]]-(pos[c[pm]] if self.mode=='relation' else 0)
        z=np.concatenate((pos.ravel(),m,v.ravel(),dm,rel.ravel(),pm,[math.log1p(elapsed),dt,float(continuous)])).astype(np.float32)
        if z.shape!=(FD,) or not np.isfinite(z).all(): raise ValueError('feature contract failed')
        self.prev=pos; self.prev_mask=m.copy(); self.last_sample=t
        self.interval.fill(True); self.gap=False
        return z

def transform(t,x,m,broken=None,global_break=None,**kwargs):
    t=np.asarray(t); x=np.asarray(x); m=np.asarray(m)
    if t.ndim!=1 or x.shape!=(len(t),K,2) or m.shape!=(len(t),K): raise ValueError('invalid sequence')
    b=np.zeros_like(m) if broken is None else np.asarray(broken)
    g=np.zeros(len(t),bool) if global_break is None else np.asarray(global_break)
    if b.shape!=m.shape or g.shape!=t.shape: raise ValueError('invalid discontinuity shape')
    f=Features(**kwargs); z=[]; ix=[]
    for i in range(len(t)):
        q=f.push(float(t[i]),x[i],m[i],b[i],bool(g[i]))
        if q is not None: z.append(q); ix.append(i)
    return np.asarray(ix,dtype=np.int64),np.asarray(z,dtype=np.float32).reshape(-1,FD)

def collate(sequences):
    """Right padding is not a landmark mask. Empty clips must abstain upstream."""
    import torch
    if not sequences or any(s.ndim!=2 or s.shape[1]!=FD or len(s)==0 for s in sequences): raise ValueError('empty/invalid clip')
    n=max(map(len,sequences)); x=torch.zeros(len(sequences),n,FD); valid=torch.zeros(len(sequences),n,dtype=torch.bool)
    for i,s in enumerate(sequences):
        if not np.isfinite(s).all(): raise ValueError('nonfinite features')
        x[i,:len(s)]=torch.from_numpy(s); valid[i,:len(s)]=True
    return x,valid
