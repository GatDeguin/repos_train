"""Secondary controls. Matched durations on both sides, static and shuffled bins."""

from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .units import collate
from .v6 import SEEDS
from .v6_score import average, load
from .v8_assignment import _ids, _logp, _metrics, _preflight, _prior, _targets
from .v8_predict import MODELS, args, save, select
from .v8_probe import evaluate, models


def equalize(items):
    """Both sides undergo the same interpolation to their pair's mean bin count."""
    if not items or len(items) % 2:
        raise ValueError("unpaired")
    return [
        F.interpolate(
            x.float().T[None],
            size=(len(x) + len(items[i ^ 1]) + 1) // 2,
            mode="linear",
            align_corners=False,
        )[0].T.half()
        for i, x in enumerate(items)
    ]


def controls(items):
    fixed = equalize(items)
    stream = torch.Generator().manual_seed(81275)
    return {
        "equal": fixed,
        "static": [x.float().mean(0, keepdim=True).expand_as(x).half() for x in fixed],
        "shuffled": [x[torch.randperm(len(x), generator=stream)] for x in fixed],
    }


@torch.inference_mode()
def run(m, items, target):
    yy, content, _, valid = target
    values = []
    for k in range(0, len(valid), 12):
        idx = valid[k : k + 12]
        y = pad_sequence([yy[i] for i in idx], batch_first=True)
        x, n = collate([items[i] for i in idx])
        mem = m.net.encode(x, n)[0]
        swap = torch.arange(len(idx)) ^ 1
        values.append(
            torch.stack(
                [
                    _logp(m.net, mem, y, content),
                    _logp(m.net, tuple(z[swap] for z in mem), y, content),
                ],
                1,
            )
        )
    return _metrics(torch.cat(values))


def main():
    p = args()
    p.add_argument("prior", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    panels = ("test", "unseen", "dev", "fresh_dev", "fresh_test")
    nets = _preflight(a, panels, MODELS, SEEDS)
    prior = _prior(a)
    # The zero normalized predictor outputs the vector of TRAIN means.
    base, trained = models(a.out)
    with torch.no_grad():
        for head in (base.reconstruct, base.future):
            head.weight.zero_()
            head.bias.zero_()
    out = {}
    for panel in panels:
        label = panel if panel == "unseen" else panel + "_filtered"
        rows, items, audit = select(a, panel)
        if audit != load(a.out / panel / "audit.json"):
            raise ValueError("changed input")
        ids = _ids(panel, rows, prior)
        data = [items[i] for i in ids]
        target = _targets(
            next(iter(nets.values())).vocab, [rows[i]["text"] for i in ids]
        )
        views = controls(data)
        runs = {
            name: {mode: run(m, x, target) for mode, x in views.items()}
            for name, m in nets.items()
        }
        result = {arm: average([runs[f"{arm}{s}"] for s in SEEDS]) for arm in MODELS}
        out[label] = {
            "eligible_pairs": len(target[3]) // 2,
            "runs": runs,
            "arms": result,
            "zero_normalized_baseline": evaluate((base, trained), data),
        }
        print(label, result["V"], flush=True)
    save(a.out / "controls.json", out)


if __name__ == "__main__":
    main()
