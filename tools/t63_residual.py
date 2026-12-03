"""Research only: paired geometry subtraction using a shared causal encoder.
No geometry -> exact zero evidence, even if mask/clock are informative.
Nonlinear geometry x nuisance interactions can remain.
"""
import torch
from torch import nn
from t62_unit_evidence import Evidence

ARMS = ('baseline', 'geometry_residual', 'motion_residual')
GEOMETRY = (slice(0,208), slice(312,520), slice(624,788))


def view(x, mode):
    if x.shape[-1] != 873 or mode not in ('geometry','motion','null'):
        raise ValueError('invalid T56 layout/view')
    y=x.clone()
    if mode != 'geometry':
        y[...,GEOMETRY[0]]=0
        y[...,GEOMETRY[2]]=0
    if mode=='null':
        y[...,GEOMETRY[1]]=0
    return y


class Residual(nn.Module):
    def __init__(self, vocab, arm):
        super().__init__()
        if arm not in ARMS: raise ValueError(arm)
        self.arm=arm
        self.base=Evidence(vocab,'context')

    def forward(self, x, valid, force='normal'):
        if self.arm=='baseline': return self.base(x,valid,force)
        inp=view(x,'motion' if self.arm=='motion_residual' else 'geometry')
        out,info=self.base(inp,valid,force)
        ref,ri=self.base(view(x,'null'),valid,force)
        if not torch.equal(info['obs'],ri['obs']) or not torch.equal(info['edge'],ri['edge']):
            raise RuntimeError('matched support violated')
        return out-ref,info
