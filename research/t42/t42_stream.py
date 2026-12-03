"""Causal inference adapter for T41 Atlas. Engineering only; requires retraining.
Input frames must already be causal (no full-clip duration/resampling).
Single stream, eval mode, finite float32, no padded timesteps.
"""
import torch
from torch.nn import functional as F

class Stream:
    def __init__(self, net):
        if net.training: raise ValueError('eval mode required')
        self.net = net
        self.reset()
    def reset(self):
        self.hist = [None, None, None]
        self.n = 0
        self.total = self.maximum = self.mil = self.attmax = self.attden = self.attnum = None
    def _conv(self, x, conv, i):
        # x [1,C,1]; retain only past receptive field.
        k = (conv.kernel_size[0]-1)*conv.dilation[0]
        h = self.hist[i]
        if h is None: h = x.new_zeros(1,x.shape[1],k)
        seq = torch.cat((h,x),-1)
        self.hist[i] = seq[..., -k:] if k else seq[..., :0]
        return F.conv1d(seq,conv.weight,conv.bias,dilation=conv.dilation,groups=conv.groups)
    @torch.inference_mode()
    def step(self, frame):
        net = self.net
        if net.training or frame.ndim != 1 or not torch.isfinite(frame).all(): raise ValueError('invalid frame or mode')
        h = F.gelu(net.input(frame[None])).unsqueeze(-1)
        for i,(conv,norm) in enumerate(zip(net.conv,net.norm)):
            q = self._conv(h,conv,i)
            # GroupNorm over channels at this timestamp only, never future time.
            q = F.group_norm(q,norm.num_groups,norm.weight,norm.bias,norm.eps)
            h = h + F.gelu(q)
        u = net.factor_norm(net.factor(h.squeeze(-1)).reshape(1,4,24)).flatten(1)
        c = self._conv(u.unsqueeze(-1),net.compose,2).squeeze(-1)
        u = net.mix_norm(u + F.gelu(net.mix(c)))
        fac = u.reshape(1,4,24)
        s = (F.normalize(fac,dim=-1)*F.normalize(net.queries,dim=-1)[None]).sum(-1)
        loc = net.local(u)
        self.n += 1
        if self.n == 1:
            self.total = u; self.maximum = u; self.mil = loc
            self.attmax = s; self.attden = torch.ones_like(s); self.attnum = fac
        else:
            self.total = self.total + u; self.maximum = torch.maximum(self.maximum,u)
            self.mil = torch.logaddexp(self.mil,loc)
            m = torch.maximum(self.attmax,s)
            a,b = (self.attmax-m).exp(),(s-m).exp()
            self.attnum = self.attnum*a[...,None]+fac*b[...,None]
            self.attden = self.attden*a+b; self.attmax = m
        slots = (self.attnum/self.attden[...,None]).flatten(1)
        ev = .55*(self.mil - loc.new_tensor(self.n).log()) + .45*net.global_head(torch.cat((self.total/self.n,self.maximum,slots),-1))
        return ev.squeeze(0),loc.squeeze(0)

@torch.inference_mode()
def causal_batch(net, x):
    """Independent vectorized reference for final output and all local logits."""
    h = F.gelu(net.input(x)).T.unsqueeze(0)
    for conv,norm in zip(net.conv,net.norm):
        k=(conv.kernel_size[0]-1)*conv.dilation[0]
        q=F.conv1d(F.pad(h,(k,0)),conv.weight,conv.bias,dilation=conv.dilation,groups=conv.groups)
        q=F.group_norm(q.transpose(1,2).reshape(-1,q.shape[1],1),norm.num_groups,norm.weight,norm.bias,norm.eps).squeeze(-1).T.unsqueeze(0)
        h=h+F.gelu(q)
    u=net.factor_norm(net.factor(h.transpose(1,2)).reshape(1,len(x),4,24)).flatten(2)
    conv=net.compose; k=(conv.kernel_size[0]-1)*conv.dilation[0]
    c=F.conv1d(F.pad(u.transpose(1,2),(k,0)),conv.weight,conv.bias,dilation=conv.dilation,groups=conv.groups).transpose(1,2)
    u=net.mix_norm(u+F.gelu(net.mix(c)))
    fac=u.reshape(1,len(x),4,24)
    s=(F.normalize(fac,dim=-1)*F.normalize(net.queries,dim=-1)[None,None]).sum(-1)
    slots=(fac*s.softmax(1)[...,None]).sum(1).flatten(1)
    loc=net.local(u)
    ev=.55*(torch.logsumexp(loc,1)-loc.new_tensor(len(x)).log())+.45*net.global_head(torch.cat((u.mean(1),u.amax(1),slots),-1))
    return ev[0],loc[0]
