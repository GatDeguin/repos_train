"""Experimental binding of quantities to units with a separate assisted edit diagnostic."""

import argparse
import itertools
from collections import Counter
from pathlib import Path

import numpy as np

from . import v24_motion as m
from . import v25_local as loc
from . import v25_train as train
from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v23_text import load, tokens
from .v24_extent import comparator, extent

TRAINED = "c2a421f7fa5faeadd148d250c7246321f3dc276f912750f09ef46b963b4767e8"
ASSESS = "0290af8df4fa95d3ed347de510b6c0a55dc3267bffa8b13e72f3bd68ae0f6e01"
SCORE = "75122f6606542c51058f43f87e36e974b10016fe265f5f58158271d641f7fcc1"
MODES = (
    "real",
    "static",
    "shuffled",
    "reverse",
    "blank",
    "hands",
    "removed",
    "control",
)


def evidence(net, v):
    raw = {k: m.raw(net[k], v, k) for k in train.KINDS}
    return {k: m.readout(z) for k, z in raw.items()}, raw["M"]


def probes(v, pred, raw):
    a, b = pred["M"]["span"]
    c = a + 4
    info = extent(raw)
    span = info["span"] if info else [a, b]
    ctrl = comparator(v, info) if info else None
    if not info:
        comp, energy = m.matched(v, span)
        ctrl = {"control": comp, "energy": energy}
    variants = {
        "real": v,
        "static": np.repeat(v[c : c + 1], len(v), axis=0),
        "shuffled": m.alter(v, "shuffle"),
        "reverse": m.alter(v, "reverse"),
        "blank": m.alter(v, "null"),
        "hands": m.alter(v, "hands"),
        "removed": m.hide(v, span),
        "control": m.hide(v, ctrl["control"]) if ctrl else None,
    }
    return variants, {
        "mask_span": span,
        "mask_control": ctrl and ctrl["control"],
        "energy": ctrl and ctrl["energy"],
    }


def lexical(dec, v, n, w):
    # Lexical evidence only. No change to transitions, repetition cost, order, or beam.
    y = v.copy()
    for word in (n, w if n else ""):
        if word:
            y[1 + dec.vocab.index(word)] += 0.72
    return dec.generate(y)


def constrained(dec, plain, piece):
    # Numeric suppression and insertion are explicitly scored as a restricted edit.
    chunk = tokens(piece)
    rest = [w for w in tokens(plain) if not loc.numeric(w) and w not in chunk]
    if not chunk:
        return " ".join(rest)

    def score(i):
        p = rest[:i] + chunk + rest[i:]
        idx = [dec.vocab.index(w) for w in p]
        return float(sum(dec.adj[a, b] for a, b in itertools.pairwise(idx)))

    i = max(range(len(rest) + 1), key=score)
    return " ".join(rest[:i] + chunk + rest[i:])


def local(model, x, pred, floor, pos):
    c = pred["M"]["span"][0] + 4
    w, s = model.predict(x, c)
    n = train.decision(pred, floor)
    return {
        "number": n,
        "unit": w if n else "",
        "guess": w,
        "activation": s,
        "span": pred["M"]["span"],
        "readers": pred,
        "fragment": loc.pair(n, w, pos),
        "manual": loc.pair(pred["M"]["word"], w, pos),
    }


def inspect(v, net, unit, dec, pos, floor, support, constant):
    pred, raw = evidence(net, v)
    views, meta = probes(v, pred, raw)
    for tag, x in views.items():
        if x is None:
            continue
        p = pred if tag == "real" else evidence(net, x)[0]
        r = local(unit, x, p, floor, pos)
        n, w = r["number"], r["unit"]
        # Recompute visual generator features even on the ablated inputs.
        vec = dec.estimate(x)
        r["free"] = lexical(dec, vec, n, w)
        if tag == "real":
            r["plain"] = dec.generate(vec)
            r["restricted"] = constrained(dec, r["plain"], r["fragment"])
            r["constant"] = lexical(dec, vec, n, constant)
            r["only_number"] = lexical(dec, vec, n, "")
            r["only_unit"] = lexical(dec, vec, r["guess"], "")
            r["all_fixed"] = {word: loc.pair(n, word, pos) for word in pos}
        r["adapted"] = ""
        if support:
            est = support.estimate(x, r["span"][0] + 4)
            r.update(
                support=est,
                adapted=support.render(n, est),
                assisted_manual=support.render(p["M"]["word"], est),
            )
        meta[tag] = r
    return meta


def detail(v):
    a = v["real"]
    est = a.get("support", {})
    return dict(
        span=a["span"],
        number=a["number"],
        unit=a["unit"],
        fragment=a["fragment"],
        spanish=a["free"],
        adapted=a["adapted"],
        ref_span=est.get("ref_span"),
        ref=est.get("ref", ""),
        mask_span=v["mask_span"],
        mask_control=v["mask_control"],
        **{k: v.get(k, {}).get("fragment", "") for k in MODES[1:]},
    )


def auxiliary(t, z, u, out, fit, pos):
    aux = {}
    for i in map(str, t["dev"]):
        g = t["rows"][i]["group"]
        train_labels = {
            j: q for j, q in t["units"].items() if t["rows"][j]["group"] != g
        }
        model = loc.Unit(z, train_labels)
        p = out / f"g{g}.safetensors"
        if digest(p) != fit["dev"][str(g)]:
            raise ValueError("dev model")
        net = train.nets(p)
        aux[i] = {}
        for route, x in [("archive", z[i]), ("native", u[i])]:
            a = evidence(net, x)[0]
            aux[i][route] = local(model, x, a, fit["floor"], pos)
    return aux


def run(root, out):
    t, z, u, _rows, _spans, _tr, test, x, y = train.intake(root)
    fit = read(out / "train.json", TRAINED)
    dest = out / "spanish"
    if (
        fit["release"]
        or digest(dest / "state.npz") != fit["weights"]
        or digest(dest / "config.json") != fit["config"]
        or digest(root / "base25/evalrun.py") != ASSESS
        or digest(root / "base25/score.py") != SCORE
    ):
        raise ValueError("wrong model or assessment")
    dec = load(dest)
    net = train.nets(root / "r24/weights.safetensors")
    model = loc.Unit(z, t["units"])
    support = loc.Support(t, z)
    pos = loc.order(t)
    modal = Counter(q[0] for q in t["units"].values()).most_common(1)[0][0]
    h = train.write_arrays(
        out / "local.safetensors",
        dict(
            x=model.x,
            coeff=model.coeff,
            scale=np.array([model.scale]),
            **{"template." + k: v for k, v in support.bank.items()},
            **{"entity." + k: v for k, v in support.entities.items()},
        ),
    )
    seal = save(
        out / "lock.json",
        {
            "assessment": ASSESS,
            "metric": SCORE,
            "trained": TRAINED,
            "weights": h,
            "order": pos,
            "majority": modal,
            "names": model.names,
            "release": False,
            "skip": t["skip"],
            "subtitle": None,
        },
    )
    print("locked", seal, flush=True)
    record = {
        "oof_units": save(out / "oof_units.json", loc.units_oof(t, z)),
        "auxiliary": save(out / "auxiliary.json", auxiliary(t, z, u, out, fit, pos)),
    }
    results = {}
    for i in test:
        results[i] = {}
        for route, bank in [("archive", x), ("native", y)]:
            if i in bank:
                results[i][route] = inspect(
                    bank[i],
                    net,
                    model,
                    dec,
                    pos,
                    fit["floor"],
                    None if i in t["skip"] else support,
                    modal,
                )
        if len(results) % 10 == 0:
            print("finished", len(results), flush=True)
    record["trace"] = save(out / "trace.json", results)
    for name in [
        "free",
        "plain",
        "restricted",
        "fragment",
        "manual",
        "adapted",
        "constant",
        "only_number",
        "only_unit",
        *MODES[1:],
    ]:
        k, field = (name, "free") if name in MODES else ("real", name)
        strings = {
            i: {r: v.get(k, {}).get(field, "") for r, v in item.items()}
            for i, item in results.items()
        }
        record[name] = save(out / (name + ".json"), strings)
    record["view"] = save(
        out / "view.json",
        {i: {r: detail(v) for r, v in item.items()} for i, item in results.items()},
    )
    print(
        "sealed",
        save(out / "seal.json", {"lock": seal, "records": record, "release": False}),
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit", "infer", "replay", "guard"])
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("r25"))
    a = p.parse_args()
    if a.action in ("fit", "replay"):
        train.fit(a.root, a.out)
    if a.action in ("infer", "replay"):
        run(a.root, a.out)
    if a.action == "guard":
        from .v25_guard import guard

        guard(a.root, a.out)


if __name__ == "__main__":
    main()
