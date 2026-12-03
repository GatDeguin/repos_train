"""Prefix-causal T41-shaped descriptors from timestamped normalized xy+mask.
No final duration or end frame injection. Actual timestamps, no interpolation.
Emits first available native frame at/after each 16 Hz grid tick; if ticks
were missed, emits one observation and skips missed ticks. Native history is
bounded in seconds, not number of frames (requires finite acquisition rate).
"""
from collections import deque
import math
import numpy as np
K=104
class Features:
    def __init__(self): self.reset()
    def reset(self): self.h=deque(); self.t0=None; self.last=None; self.tick=0
    def step(self,t,x,m):
        t=float(t); x=np.asarray(x,np.float32); m=np.asarray(m,bool)
        if not math.isfinite(t) or (self.last is not None and t<=self.last): raise ValueError('nonmonotonic timestamp')
        if x.shape!=(K,2) or m.shape!=(K,) or not np.isfinite(x[m]).all(): raise ValueError('invalid geometry')
        if self.t0 is None: self.t0=t
        t_rel=t-self.t0; self.last=t
        x=np.where(m[:,None],x,0).astype(np.float32); m=m.copy(); self.h.append((t_rel,x,m))
        # Retain the latest predecessor at/before the longest lag, and all more recent frames.
        tol=1e-10
        while len(self.h)>1 and self.h[1][0]<=t_rel-.25+tol: self.h.popleft()
        if t_rel+tol<self.tick/16: return None
        self.tick=math.floor((t_rel+tol)*16)+1
        local=x.copy(); lm=m.copy()
        for a,b in ((33,54),(54,75),(75,K)):
            local[a:b]=x[a:b]-x[a]; lm[a:b]=m[a:b]&m[a]
        local=np.where(lm[:,None],local,0)
        vs=[]; ms=[]
        for lag in (1/16,.25):
            prev=next((p for p in reversed(self.h) if p[0]<=t_rel-lag+tol),None)
            if prev is None: dm=np.zeros(K,bool); v=np.zeros_like(x)
            else:
                pt,px,pm=prev; dm=m&pm; v=np.where(dm[:,None],(x-px)/(t_rel-pt),0)
            vs.append(v); ms.append(dm)
        # Different semantic contract from offline log(total duration).
        feat=np.concatenate([x.ravel(),local.ravel(),*[v.ravel() for v in vs],m,lm,*ms,[math.log(t_rel+1/16)]]).astype(np.float32)
        if not np.isfinite(feat).all(): raise ValueError('nonfinite features')
        return feat
