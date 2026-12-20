"""Post-seal forced-choice diagnostic. Never used to generate a translation.

Two known references are scored against two candidate videos. In particular,
reference prefixes are visible here, so accuracy cannot measure free translation.
The score is the arithmetic mean of conditional log probabilities at content
positions, then the mean of the two correct-minus-foil differences for a pair.
"""

from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from .corpus import catalog, key, sha
from .transfer import digest
from .units import collate
from .v6 import SEEDS
from .v6_score import EXCLUDE, average, load
from .v6_train import SOURCE
from .v7_folds import keep
from .v7_predict import MODES, transform
from .v7_score import KEYS
from .v8 import CUTS
from .v8_predict import MODELS, REFS, args, model, path, save, select

EPS = 1e-6
ASSIGN = ("real", "resampled", "blank", "reverse")
PANELS = ("test", "dev", "fresh_dev", "fresh_test", "unseen")


def _preflight(a, panels, arms, seeds):
    """Reject incomplete sealed runs before exposing any reference prefix."""
    models = {}
    for arm in arms:
        for seed in seeds:
            m, tag = model(a, arm, seed)
            name = f"{arm}{seed}"
            if m.config["hashes"]["es.model"] != SOURCE["es.model"] or m.net.training:
                raise ValueError("vocabulary mismatch or training mode")
            for panel in panels:
                audit = a.out / panel / "audit.json"
                n = len(load(audit))
                packet = load(path(a, panel, arm, seed))
                out = packet["outputs"]
                modes = set(MODES)
                if arm == "V" and panel in ("test", "unseen"):
                    modes.update(CUTS)
                if (
                    not n
                    or n % 2
                    or packet["name"] != name
                    or packet["model"] != tag
                    or packet["audit"] != digest(audit)
                    or set(out) != modes
                    or any(len(rows) != n for rows in out.values())
                    or out["swap"] != [out["real"][i ^ 1] for i in range(n)]
                ):
                    raise ValueError(f"unsealed predictions {panel} {name}")
            models[name] = m
    return models


def _prior(a):
    manifest = a.prior / "units5" / "training.json"
    if digest(manifest) != SOURCE["training.json"]:
        raise ValueError("wrong prior")
    c = {key(r): r for r in catalog(a.csv).values()}
    return [c[d["key"]] for d in load(manifest)]


def _ids(panel, rows, prior):
    if any(r["video_ref"] != rows[i ^ 1]["video_ref"] for i, r in enumerate(rows)):
        raise ValueError("recording mismatch")
    if panel == "unseen":
        return list(range(len(rows)))
    ix = keep(rows, prior)
    if sha("".join(key(rows[i]) for i in ix).encode()) != KEYS[panel]:
        raise ValueError("changed V7 filter")
    return ix


def _targets(vocab, refs):
    mask = torch.tensor(
        [
            i >= 4 and w.isalnum() and w not in EXCLUDE
            for i, w in enumerate(vocab.table)
        ],
        dtype=torch.bool,
    )
    ys = [torch.tensor(vocab.encode(t), dtype=torch.long) for t in refs]
    counts = [int(mask[y[1:]].sum()) for y in ys]
    valid = [
        j
        for i in range(0, len(counts), 2)
        if counts[i] and counts[i + 1]
        for j in (i, i + 1)
    ]
    return ys, mask, counts, valid


def _logp(net, memory, y, content):
    """Average only known content tokens. All prefix tokens remain in order."""
    target = y[:, 1:]
    selected = content[target]
    n = selected.sum(1)
    if not bool(n.all()):
        raise ValueError("nothing to assign")
    score = net.step(y[:, :-1], memory, memory[1][None].contiguous(), selected)[0]
    lp = score.double().log_softmax(1).gather(1, target[selected][:, None]).flatten()
    if not bool(lp.isfinite().all()):
        raise ValueError("invalid conditional log likelihood")
    group = selected.nonzero(as_tuple=True)[0]
    return lp.new_zeros(len(y)).index_add(0, group, lp) / n


@torch.inference_mode()
def _batch(m, items, words, content):
    if m.net.training or not items or len(items) % 2:
        raise ValueError("paired inputs and evaluation mode required")
    y = pad_sequence(words, batch_first=True)
    swap = torch.arange(len(items)) ^ 1
    out = {}
    for mode in ASSIGN:
        x, sizes = collate(transform(items, mode))
        memory = m.net.encode(x, sizes)[0]
        if mode == "resampled":
            # transform already exchanges the two videos, then remaps lengths.
            actual = out["real"][:, 0]
            foil = _logp(m.net, memory, y, content)
        else:
            actual = _logp(m.net, memory, y, content)
            foil = _logp(m.net, tuple(z[swap] for z in memory), y, content)
        out[mode] = torch.stack([actual, foil], 1)
    return out


def _metrics(scores):
    side = (scores[:, 0] - scores[:, 1]).reshape(-1, 2)
    delta = side.mean(1)
    wins = int((delta > EPS).sum())
    losses = int((delta < -EPS).sum())
    ties = len(delta) - wins - losses
    return {
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "accuracy": (wins + 0.5 * ties) / len(delta),
        "mean_margin": delta.mean().item(),
        "both_wins": int((side > EPS).all(1).sum()),
        "mean_own": scores[:, 0].mean().item(),
        "mean_foil": scores[:, 1].mean().item(),
    }


def _run_model(m, items, target):
    words, content, _, valid = target
    chunks = []
    for start in range(0, len(valid), 12):
        ix = valid[start : start + 12]
        chunks.append(
            _batch(m, [items[i] for i in ix], [words[i] for i in ix], content)
        )
    scores = {k: torch.cat([b[k] for b in chunks]) for k in ASSIGN}
    # Each four-number row is own/foil on the first side, then own/foil on
    # the second. No text, token sequences, or human judgments are stored.
    return (
        {k: _metrics(v) for k, v in scores.items()},
        {k: v.reshape(-1, 4).tolist() for k, v in scores.items()},
    )


def _panel(a, panel, prior, models, arms, seeds):
    rows, full, audit = select(a, panel)
    if load(a.out / panel / "audit.json") != audit:
        raise ValueError("changed visual input")
    ix = _ids(panel, rows, prior)
    items = [full[i] for i in ix]
    refs = [rows[i]["text"] for i in ix]
    target = _targets(next(iter(models.values())).vocab, refs)
    _, _, counts, valid = target
    if not valid:
        raise ValueError("no pairs with eligible content")
    runs = {}
    details = {}
    for name, m in models.items():
        runs[name], details[name] = _run_model(m, items, target)
    stats = {arm: average([runs[f"{arm}{seed}"] for seed in seeds]) for arm in arms}
    # Anonymous indexes permit stratification without redistributing captions.
    episodes = list(dict.fromkeys(rows[i]["video_ref"] for i in ix))
    return {
        "n": len(ix),
        "pairs": len(ix) // 2,
        "eligible_pairs": len(valid) // 2,
        "eligible_indices": [ix[i] for i in valid],
        "input_indices": ix,
        "counts": counts,
        "episode": [episodes.index(rows[ix[i]]["video_ref"]) for i in valid[::2]],
        "arms": stats,
        "runs": runs,
        "scores": details,
    }


def main():
    p = args()
    p.add_argument("prior", type=Path)
    p.add_argument(
        "--smoke",
        action="store_true",
        help="only first-seed V6/V7 on historical test; no file written",
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    panels = PANELS[:1] if a.smoke else PANELS
    arms = REFS if a.smoke else MODELS
    seeds = SEEDS[:1] if a.smoke else SEEDS
    models = _preflight(a, panels, arms, seeds)
    prior = _prior(a)
    result = {}
    for panel in panels:
        label = panel if panel == "unseen" else panel + "_filtered"
        d = _panel(a, panel, prior, models, arms, seeds)
        print(label, d["eligible_pairs"], "/", d["pairs"], flush=True)
        for arm, scores in d["arms"].items():
            print(arm, {k: round(scores[k]["accuracy"], 5) for k in ASSIGN}, flush=True)
        result[label] = d
    if not a.smoke:
        save(a.out / "assignment.json", result)


if __name__ == "__main__":
    main()
