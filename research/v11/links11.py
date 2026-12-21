"""TRAIN-only V11.2 experiment. With tools in PYTHONPATH: python links11.py [--check].

Requires r11/events.json, r11/{real,bag}-61*/ models and TRAIN catalog/manifest.
No existing metrics or predictions are read. --check recomputes outputs from the
saved weights in reverse order, checking dependencies, controls and scores.
"""

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from slt_lsa.corpus import key, sha
from slt_lsa.transfer import digest
from slt_lsa.v6_data import seconds
from slt_lsa.v6_score import load
from slt_lsa.v8_contrast import describe_many, evaluate
from slt_lsa.v8_data import jobs
from slt_lsa.v9_data import save
from slt_lsa.v9_score import canonical
from slt_lsa.v10_within import pair_indices
from slt_lsa.v11 import Realizers
from slt_lsa.v11_roles import ROLES
from slt_lsa.v11_surface import surface
from slt_lsa.v11_text_score import CATALOG, EVENTS, overlap, split, words
from slt_lsa.v11_vision import labels
from torch import nn

ROOT = Path("links11")
BASE = Path("r11")
CSV = Path("annotations.csv")
MANIFEST = Path("v8/prior/units5/training.json")
PROTOCOL = "8264d902c1733d94ae638df65b18a167c0a524ff71711adf48628f78c158ea23"
SEED = 11201
EPOCHS = 18
WEIGHT = ROOT / "links.safetensors"


def need(cond, why):
    if not cond:
        raise ValueError(why)


def unordered(events):
    # Nothing in this projection identifies which duplicate had which head.
    return sorted(Counter((w, r) for w, r, _ in events).elements())


def features(row, voc):
    forms, suffix = voc
    return np.asarray(
        [
            [
                forms.get(w, 1),
                ROLES.index(r),
                *[suffix.get(w[-j:], 1) for j in (1, 2, 3)],
            ]
            for w, r in row
        ],
        dtype=np.int64,
    )


def target(row, events):
    # The answer is a distribution of head forms per indistinguishable query.
    # A repeated candidate form scores via the sum of its occurrence masses.
    by = defaultdict(Counter)
    for w, r, h in events:
        by[w, r][h] += 1
    matrix = np.zeros((len(row), len(row) + 1), np.float32)
    index = {w: j + 1 for j, (w, r) in enumerate(row)}
    index[""] = 0
    count = Counter(w for w, r in row)
    for j, (w, r) in enumerate(row):
        for h, num in by[w, r].items():
            if h and count[h] <= int(w == h):
                h = ""
            matrix[j, index[h]] += num / by[w, r].total()
    return matrix


def collate(rows, ids, ys=None):
    n = max(len(rows[i][0]) for i in ids)
    x = np.zeros((len(ids), n, 5), np.int64)
    same = np.zeros((len(ids), n + 1, n + 1), np.float32)
    y = np.zeros((len(ids), n, n + 1), np.float32)
    for j, i in enumerate(ids):
        row, feat = rows[i]
        x[j, : len(row)] = feat
        last = {w: k + 1 for k, (w, r) in enumerate(row)}
        same[j, 0, 0] = 1
        for k, (w, _) in enumerate(row):
            same[j, k + 1, last[w]] = 1
        if ys is not None:
            y[j, : len(row), : len(row) + 1] = ys[i]
    return tuple(map(torch.from_numpy, (x, same, y)))


class Links(nn.Module):
    def __init__(self, voc):
        super().__init__()
        self.form = nn.Embedding(len(voc[0]) + 2, 36, padding_idx=0)
        self.role = nn.Embedding(len(ROLES), 24, padding_idx=0)
        self.end = nn.Embedding(len(voc[1]) + 2, 12, padding_idx=0)
        self.proj = nn.Sequential(
            nn.Linear(96, 80), nn.LayerNorm(80), nn.GELU(), nn.Dropout(0.14)
        )
        self.context = nn.MultiheadAttention(80, 4, batch_first=True)
        self.mix = nn.Sequential(
            nn.Linear(160, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.10)
        )
        self.query = nn.Linear(96, 64)
        self.head = nn.Linear(96, 64)
        self.null = nn.Linear(96, 1)

    def forward(self, x):
        valid = x[:, :, 0] != 0
        z = self.proj(
            torch.cat(
                [
                    self.form(x[:, :, 0]),
                    self.role(x[:, :, 1]),
                    self.end(x[:, :, 2:]).flatten(2),
                ],
                2,
            )
        )
        context = self.context(z, z, z, key_padding_mask=~valid, need_weights=False)[0]
        f = self.mix(torch.cat((z, context), 2))
        logits = self.query(f) @ self.head(f).transpose(1, 2) / 8
        invalid = ~valid[:, None, :] | torch.eye(x.size(1), dtype=torch.bool)[None]
        return torch.cat((self.null(f), logits.masked_fill(invalid, -1e8)), 2).softmax(
            2
        )


def groups(rows, size):
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    return [order[i : i + size] for i in range(0, len(order), size)]


def train(voc, events):
    start = time.process_time()
    model = Links(voc)
    inputs = [unordered(r) for r in events]
    rows = [(x, features(x, voc)) for x in inputs]
    ys = [target(x, y) for x, y in zip(inputs, events, strict=True)]
    # Cache length-bucketed tensors for this fixed CPU budget.
    batches = [collate(rows, ids, ys) for ids in groups(rows, 64)]
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.0003)
    rng = np.random.default_rng(SEED)
    trace = []
    for epoch in range(EPOCHS):
        losses = []
        for i in rng.permutation(len(batches)):
            if time.process_time() - start >= 173:
                break
            x, same, y = batches[i]
            opt.zero_grad(set_to_none=True)
            pred = model(x) @ same
            loss = -(y * pred.clamp_min(1e-12).log()).sum() / y.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        if not losses:
            break
        sched.step()
        cpu = time.process_time() - start
        rec = {
            "epoch": epoch + 1,
            "steps": len(losses),
            "loss": sum(losses) / len(losses),
            "cpu": cpu,
        }
        trace.append(rec)
        print(rec, flush=True)
        if len(losses) < len(batches):
            break
    need(trace and time.process_time() - start < 180, "CPU budget")
    save_file(model.state_dict(), str(WEIGHT))
    save(
        ROOT / "model.json",
        {
            "sha": digest(WEIGHT),
            "plan": digest(ROOT / "plan.json"),
            "trace": trace,
            "batches_per_epoch": len(batches),
        },
    )


def choose(row, prob):
    emitted = []
    used = defaultdict(Counter)
    for (w, r), p in zip(row, prob, strict=True):
        options = Counter({"": p[0]})
        for (v, _), mass in zip(row, p[1:], strict=True):
            options[v] += mass
        h = min(
            options, key=lambda h: (-round(options[h] / (1 + used[w, r][h]), 11), h)
        )
        used[w, r][h] += 1
        emitted.append([w, r, h])
    return sorted(emitted)


@torch.inference_mode()
def predict(voc, bags, check):
    model = Links(voc)
    model.load_state_dict(load_file(str(WEIGHT)))
    model.double().eval()
    rows = [(x, features(x, voc)) for x in bags]
    out = [None] * len(rows)
    for ids in groups(rows, 37 if check else 64):
        x, _, _ = collate(rows, ids)
        for j, p in zip(ids, model(x).tolist(), strict=True):
            n = len(bags[j])
            out[j] = choose(bags[j], [r[: n + 1] for r in p[:n]])
    return out


def rules(events, episodes):
    lex, _ = labels(events, episodes)
    restricted = {(w, r): choices for w, r, _, choices in lex}
    counts = defaultdict(Counter)
    for seq in events:
        for w, r, h in seq:
            counts[w, r][h] += 1
    full = {q: sorted(c, key=lambda h: (-c[h], h)) for q, c in counts.items()}
    return {"frequency": restricted, "unfiltered": full, "strip_heads": {}}


def baseline(row, lookup):
    count = Counter(w for w, r in row)
    return [
        [
            w,
            r,
            next(
                (h for h in lookup.get((w, r), ()) if not h or count[h] > int(w == h)),
                "",
            ),
        ]
        for w, r in row
    ]


def counts(rows):
    return Counter(tuple(e) for e in rows if e[2])


def accuracy(gold, est, idx, vocab):
    out = {}
    for kind, cond in [
        ("link", lambda w, r, h: True),
        ("neg", lambda w, r, h: r == "neg"),
        ("question", lambda w, r, h: r == "question"),
        ("oov_governor", lambda w, r, h: h not in vocab),
    ]:
        n = hits = emitted = 0
        for i in idx:
            ref = counts(e for e in gold[i] if cond(*e))
            pred = counts(e for e in est[i] if cond(*e))
            n += ref.total()
            emitted += pred.total()
            hits += (ref & pred).total()
        out[kind] = {
            "n": n,
            "emitted": emitted,
            "correct": hits,
            "accuracy": hits / n if n else None,
            "precision": hits / emitted if emitted else None,
        }
    return out


def score(fit, held, gold, est, generated, voc):
    refs = [r["text"] for r in held]
    episodes = [r["video_ref"] for r in held]
    pairs = pair_indices(
        episodes, [seconds(r) for r in held], list(map(key, held))
    ).tolist()
    clean, excluded = overlap([r["text"] for r in fit], refs)
    need(len({i for p in pairs for i in p}) == 2 * len(pairs), "repeated pair")
    out = {"pair_indices": pairs, "clean_indices": sorted(clean), "excluded": excluded}
    texts = set(refs)
    for vals in generated.values():
        texts.update(vals)
    texts.update(canonical(t) for t in list(texts))
    desc = describe_many(sorted(texts))
    for name, idx, ps in [
        ("all", list(range(len(held))), pairs),
        ("clean", sorted(clean), [p for p in pairs if set(p) <= clean]),
    ]:
        pos = [i for p in ps for i in p]
        panel = out[name] = {"n": len(idx), "pairs": len(ps), "modes": {}}

        def subset(x, sel):
            return [x[j] for j in sel]

        raw = subset(refs, pos)

        def semantic(hyp, raw=raw):
            return {
                "raw": evaluate(raw, hyp, desc),
                "canonical": evaluate(
                    list(map(canonical, raw)), list(map(canonical, hyp)), desc
                ),
            }

        panel["identity"] = semantic(raw)
        panel["inverted"] = semantic([raw[j ^ 1] for j in range(len(raw))])
        for mode in ("raw", "canonical"):
            m = panel["identity"][mode]
            need(
                m["successes"] == m["eligible_pairs"]
                and panel["inverted"][mode]["successes"] == 0,
                "semantic controls",
            )
        for mode, hyp in generated.items():
            val = panel["modes"][mode] = accuracy(gold, est[mode], idx, voc[0])
            val["surface"] = surface(subset(refs, idx), subset(hyp, idx), False)
            val["paired_surface"] = surface(raw, subset(hyp, pos), True)
            val.update(semantic(subset(hyp, pos)))
            print(
                name,
                mode,
                val["link"],
                val["neg"],
                "bigram",
                val["surface"]["bigram"],
                "WER",
                val["surface"]["wer"],
                "V8",
                [
                    (val[t]["successes"], val[t]["eligible_pairs"])
                    for t in ("raw", "canonical")
                ],
                flush=True,
            )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    check = ap.parse_args().check
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    need(
        digest(ROOT / "PROTOCOL.md") == PROTOCOL
        and digest(BASE / "events.json") == EVENTS
        and digest(CSV) == CATALOG,
        "changed sources",
    )
    fit, held = split([row for row, _ in jobs(CSV, MANIFEST)])
    lang = Realizers(BASE)
    train_ids, ids = [list(map(key, s)) for s in (fit, held)]
    need(
        (lang.train, lang.held)
        == tuple(sha("".join(k).encode()) for k in (train_ids, ids)),
        "mismatched cohorts",
    )
    data = load(BASE / "events.json")
    need(set(data) == set(train_ids + ids) and len(set(data)) == 6744, "invalid cohort")
    ys = [data[k] for k in train_ids]
    forms = Counter(w for row in ys for w, r, h in row)
    endings = Counter(w[-j:] for row in ys for w, r, h in row for j in (1, 2, 3))
    voc = [
        {w: i + 2 for i, w in enumerate(sorted(w for w, c in freq.items() if c >= 2))}
        for freq in (forms, endings)
    ]
    plan = {
        "protocol": PROTOCOL,
        "script": digest(Path(__file__)),
        "catalog": CATALOG,
        "train_manifest": digest(MANIFEST),
        "events": EVENTS,
        "train": lang.train,
        "held": lang.held,
        "fit_n": len(fit),
        "held_n": len(held),
        "seed": SEED,
        "epochs": EPOCHS,
        "batch": 64,
        "cpu_seconds": 180,
        "torch": str(torch.__version__),
        "realizers": lang.cards,
        "vocabulary": voc,
        "assisted": True,
        "release": False,
    }

    def emit(name, value):
        path = ROOT / name
        if check:
            need(load(path) == value, "replay mismatch " + name)
        else:
            save(path, value)

    emit("plan.json", plan)
    print("PLAN", digest(ROOT / "plan.json"), "PROTOCOL", PROTOCOL, flush=True)
    if not check:
        need(not WEIGHT.exists(), "existing fit")
        train(voc, ys)
    card = load(ROOT / "model.json")
    need(
        card["plan"] == digest(ROOT / "plan.json") and digest(WEIGHT) == card["sha"],
        "stale checkpoint",
    )
    fixed = rules(ys, [r["video_ref"] for r in fit])
    gold = [data[k] for k in ids]
    bags = [unordered(row) for row in gold]
    need(
        all(
            unordered([[w, r, "garbage"] for w, r, h in reversed(row)]) == b
            for row, b in zip(gold, bags, strict=True)
        ),
        "order leak",
    )
    order = list(reversed(bags)) if check else bags
    predicted = predict(voc, order, check)
    est = {
        "learned": predicted[::-1] if check else predicted,
        **{m: [baseline(row, d) for row in bags] for m, d in fixed.items()},
    }
    generated = {}
    for m, events in est.items():
        for row, b in zip(events, bags, strict=True):
            freq = Counter(w for w, r in b)
            need(
                unordered(row) == b
                and all(not h or freq[h] > int(h == w) for w, r, h in row),
                "invalid output",
            )
        outputs = lang.generate(events[::-1] if check else events)
        generated[m] = outputs[::-1] if check else outputs
        need(
            all(
                sorted(words(t)) == [w for w, r in b]
                for t, b in zip(generated[m], bags, strict=True)
            ),
            "drift in words",
        )
        print("generated", m, len(outputs), flush=True)
    emit(
        "predictions.json",
        {
            "keys": ids,
            "events": est,
            "text": generated,
            "model": digest(ROOT / "model.json"),
        },
    )
    result = score(fit, held, gold, est, generated, voc)
    result.update(
        assisted=True,
        release=False,
        seal=digest(ROOT / "predictions.json"),
        model=digest(ROOT / "model.json"),
        protocol=PROTOCOL,
    )
    emit("summary.json", result)
    print("OK", digest(ROOT / "summary.json"), flush=True)


if __name__ == "__main__":
    main()
