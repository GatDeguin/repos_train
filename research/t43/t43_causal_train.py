"""T43: differentiable causal Atlas forward; right-padded sequences only.
No changes to parameter names. Input must already be prefix-causal.
"""
import torch
from torch.nn import functional as F


def causal_forward(net, features, valid):
    if features.ndim != 3 or features.shape[-1] != net.input.in_features:
        raise ValueError('feature shape')
    if valid.dtype != torch.bool or valid.shape != features.shape[:2] or valid.device != features.device:
        raise ValueError('mask shape/type/device')
    if not features.is_floating_point() or not features.shape[0] or not features.shape[1]:
        raise ValueError('empty or nonfloating input')
    lengths = valid.sum(1)
    if (lengths == 0).any() or (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError('valid must be nonempty contiguous prefix')
    keep = valid[..., None]
    clean = torch.where(keep, features, 0.)
    if not torch.isfinite(clean).all():
        raise ValueError('nonfinite valid feature')
    b, t, _ = features.shape
    def left(x, conv):
        k = (conv.kernel_size[0]-1)*conv.dilation[0]
        return F.conv1d(F.pad(x, (k, 0)), conv.weight, conv.bias,
                        dilation=conv.dilation, groups=conv.groups)
    h = torch.where(keep, F.gelu(net.input(clean)), 0.).transpose(1,2)
    for conv, norm in zip(net.conv, net.norm):
        q = left(h, conv)
        c = q.shape[1]
        q = F.group_norm(q.transpose(1,2).reshape(b*t,c,1), norm.num_groups,
                         norm.weight, norm.bias, norm.eps).reshape(b,t,c).transpose(1,2)
        h = torch.where(valid[:,None,:], h+F.gelu(q), 0.)
    groups, width = net.queries.shape
    u = net.factor_norm(net.factor(h.transpose(1,2)).reshape(b,t,groups,width)).flatten(2)
    u = torch.where(keep, u, 0.)
    c = left(u.transpose(1,2), net.compose).transpose(1,2)
    u = torch.where(keep, net.mix_norm(u+F.gelu(net.mix(c))), 0.)
    fac = u.reshape(b,t,groups,width)
    s = (F.normalize(fac,dim=-1)*F.normalize(net.queries,dim=-1)[None,None]).sum(-1)
    slots = (fac*s.masked_fill(~keep,-torch.inf).softmax(1)[...,None]).sum(1).flatten(1)
    loc = torch.where(keep,net.local(u),0.)
    n = lengths.to(u.dtype)[:,None]
    mil = torch.logsumexp(loc.masked_fill(~keep,-torch.inf),1)-n.log()
    ev = .55*mil+.45*net.global_head(torch.cat((u.sum(1)/n,u.masked_fill(~keep,-torch.inf).amax(1),slots),-1))
    return ev, loc
