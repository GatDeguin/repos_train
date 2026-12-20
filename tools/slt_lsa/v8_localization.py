"""Exploratory. Test learned local evidence after sealing. No subtitle prefix.

Within each pair, score each unique active content id present on only one side.
Check whether the learned evidence ranks the right clip higher. Independently,
for each such id, blank the most active 250 ms bin vs a bin half a clip away.
Only report score sensitivity. A maximum is selected by the same model, hence
effects at this bin cannot establish a true sign boundary.
"""

from pathlib import Path
from statistics import mean

import torch

from .transfer import digest
from .units import collate
from .v6 import SEEDS
from .v6_score import average, load
from .v8_assignment import _ids, _prior
from .v8_predict import args, model, save, select


def erased(item, t):
    x = item.clone()
    x[t] = 0
    return x


def report(deltas):
    if not deltas:
        raise ValueError("empty diagnostic")
    return {
        "n": len(deltas),
        "mean": mean(deltas),
        "wins": sum(d > 1e-6 for d in deltas),
        "losses": sum(d < -1e-6 for d in deltas),
        "ties": sum(abs(d) <= 1e-6 for d in deltas),
    }


@torch.inference_mode()
def score(m, items, ref):
    idx = {t: j for j, t in enumerate(m.config["active"])}
    words = [set(m.vocab.encode(t)).intersection(idx) for t in ref]
    peaks = []
    evidence = []
    for k in range(0, len(items), 12):
        x, n = collate(items[k : k + 12])
        aux = m.net.encode(x, n)[1]
        for j, t in enumerate(n):
            peaks.append(aux["local"][j, :t].argmax(0))
            evidence.append(aux["evidence"][j])
    jobs = []
    margins = []
    for i, x in enumerate(items):
        sides = []
        for w in sorted(words[i] - words[i ^ 1]):
            c = idx[w]
            peak = int(peaks[i][c])
            sides.append(float(evidence[i][c] - evidence[i ^ 1][c]))
            if len(x) > 1:
                jobs.append((i, c, peak, (peak + len(x) // 2) % len(x)))
        margins.append(sides)
    pair = [
        0.5 * (mean(a) + mean(b))
        for a, b in zip(margins[::2], margins[1::2], strict=True)
        if a and b
    ]
    peak_gap = []
    control_gap = []
    for k in range(0, len(jobs), 12):
        batch = jobs[k : k + 12]
        f = [erased(items[i], t) for i, c, p, q in batch for t in (p, q)]
        s = m.net.encode(*collate(f))[1]["evidence"]
        for j, (i, c, p, q) in enumerate(batch):
            peak_gap.append(float(evidence[i][c] - s[2 * j, c]))
            control_gap.append(float(evidence[i][c] - s[2 * j + 1, c]))
    return {
        "pairs": len(items) // 2,
        "rank": report(pair),
        "peak_drop": report(peak_gap),
        "offset_drop": report(control_gap),
        "extra_drop": report(
            [a - b for a, b in zip(peak_gap, control_gap, strict=True)]
        ),
    }


def main():
    p = args()
    p.add_argument("prior", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    prior = _prior(a)
    seals = load(a.out / "seals.json")
    out = {}
    for panel in ("test", "unseen", "fresh_test", "dev", "fresh_dev"):
        rows, items, audit = select(a, panel)
        ids = _ids(panel, rows, prior)
        runs = []
        for seed in SEEDS:
            m, tag = model(a, "V", seed)
            name = f"V{seed}"
            file = a.out / panel / (name + ".json")
            if (
                digest(file) != seals[panel + "/" + name]
                or load(file)["model"] != tag
                or load(a.out / panel / "audit.json") != audit
            ):
                raise ValueError("not sealed")
            runs.append(
                score(m, [items[i] for i in ids], [rows[i]["text"] for i in ids])
            )
        label = panel if panel == "unseen" else panel + "_filtered"
        out[label] = {
            "runs": dict(zip(map(str, SEEDS), runs, strict=True)),
            "mean": average(runs),
        }
        print(label, out[label]["mean"], flush=True)
    save(a.out / "localization.json", out)


if __name__ == "__main__":
    main()
