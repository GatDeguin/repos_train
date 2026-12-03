"""Post-freeze reciprocal source audit; no training, network or corpus access.
Use T52 pair_tensors(cal_plan, cal_native, mode), cal_y and cal_plan.
Both targets are scored with identical source tensors (including clock/mask).
"""
import json
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


@torch.inference_mode()
def reciprocal(net, positive, negative, targets, plan, batch=32, tol=1e-6):
    if not (len(positive) == len(negative) == len(targets) == len(plan) > 0):
        raise ValueError("pair denominator mismatch")
    if positive.shape != negative.shape or batch < 1 or tol < 0:
        raise ValueError("invalid pair layout or tolerance")
    index = {p['anchor']: i for i, p in enumerate(plan)}
    if len(index) != len(plan):
        raise ValueError("duplicate anchor")
    if any(p['donor'] not in index or p['donor'] == p['anchor'] for p in plan):
        raise ValueError("invalid donor")
    if any(y.ndim != 1 or len(y) < 2 or y[0] != 1 or y[-1] != 2 or (y == 0).any() for y in targets):
        raise ValueError("expected complete BOS/target/EOS sequence without PAD")
    net.eval()
    rows = []
    for start in range(0, len(plan), batch):
        ids = list(range(start, min(start + batch, len(plan))))
        xa, xb = positive[ids], negative[ids]
        ya = [targets[i] for i in ids]
        yb = [targets[index[plan[i]['donor']]] for i in ids]
        y = pad_sequence(ya + ya + yb + yb, batch_first=True, padding_value=0).to(xa.device)
        x = torch.cat([xa, xb, xa, xb], dim=0)
        gold = y[:, 1:]
        logits = net(x, y[:, :-1])
        losses = F.cross_entropy(logits.transpose(1, 2), gold, ignore_index=0, reduction='none')
        nll = losses.double().sum(dim=1) / (gold != 0).sum(dim=1)
        if not torch.isfinite(nll).all():
            raise ValueError("nonfinite score")
        a, b, c, d = nll.reshape(4, len(ids)).cpu().tolist()
        for i, av, bv, cv, dv in zip(ids, a, b, c, d):
            f, r = bv - av, cv - dv
            rows.append({'anchor': plan[i]['anchor'], 'donor': plan[i]['donor'],
                         'forward': f, 'backward': r, 'interaction': (f+r)/2})
    def credit(x):
        return 1.0 if x > tol else 0.0 if x < -tol else 0.5
    n = len(rows)
    summary = {'anchors': n, 'forward_credit': sum(credit(r['forward']) for r in rows)/n,
               'backward_credit': sum(credit(r['backward']) for r in rows)/n,
               'interaction_credit': sum(credit(r['interaction']) for r in rows)/n,
               'both_correct': sum(r['forward'] > tol and r['backward'] > tol for r in rows),
               'interaction_ties': sum(abs(r['interaction']) <= tol for r in rows),
               'mean_interaction': sum(r['interaction'] for r in rows)/n}
    return summary, rows


class Fixture(torch.nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def forward(self, x, y):
        v = x[:, 0, 0].reshape(-1, 1).expand_as(y)
        zero = torch.zeros_like(v)
        if self.kind == 'semantic':
            return torch.stack([zero, zero, zero, 3*v, -3*v, zero], dim=-1)
        # Source-dependent mass on unrelated token; both targets equally affected.
        return torch.stack([zero, zero, zero, zero, zero, 3*v], dim=-1)


def selftest():
    torch.set_num_threads(1)
    x = torch.tensor([[[1.]], [[-1.]]])
    targets = [torch.tensor([1, 3, 2]), torch.tensor([1, 4, 2])]
    plan = [{'anchor': 'a', 'donor': 'b'}, {'anchor': 'b', 'donor': 'a'}]
    s, _ = reciprocal(Fixture('semantic'), x, x.flip(0), targets, plan)
    q, rows = reciprocal(Fixture('source_only'), x, x.flip(0), targets, plan)
    z, _ = reciprocal(Fixture('semantic'), x, x.clone(), targets, plan)
    assert s['both_correct'] == 2 and s['interaction_credit'] == 1
    assert q['interaction_credit'] == .5 and q['interaction_ties'] == 2 and q['both_correct'] == 0
    assert all(abs(r['forward']) > 1e-6 for r in rows)
    assert z['interaction_credit'] == .5 and z['interaction_ties'] == 2
    # Repeat with unequal target length and a distinct final PAD introduced only by batching.
    longer = [targets[0], torch.tensor([1, 4, 4, 2])]
    p, _ = reciprocal(Fixture('semantic'), x, x.flip(0), longer, plan, batch=2)
    p1, _ = reciprocal(Fixture('semantic'), x, x.flip(0), longer, plan, batch=1)
    assert p['both_correct'] == 2 and abs(p['mean_interaction']-p1['mean_interaction']) < 1e-6
    return {'scope': 'synthetic real PyTorch forward only; no LSA inference or training',
            'torch': str(torch.__version__), 'semantic_fixture': s, 'source_only_fixture': q,
            'identical_source_fixture': z, 'unequal_length_fixture': p}


if __name__ == '__main__':
    print(json.dumps(selftest(), indent=2))
