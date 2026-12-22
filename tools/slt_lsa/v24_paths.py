"""Paired perturbation of two branches of the same visual input."""

import argparse
from pathlib import Path

from safetensors.numpy import load_file

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v24 import DOC, decoder, inputs
from .v24_motion import hide
from .v24_score import TARGET
from .v24_stability import PREVIOUS
from .v24_transfer import EXTENT, adapt, quantity

RULE = "517c6f9259bb940fa8582216401bfe92d5da625a5f867f8860d62519d211700b"
SECOND = "582c6ca29fea0427d65afe76e11e600c633cf6234ffae401cb01f0e78ac4f2f6"


def summarize(d, j):
    evidence = {k: quantity(v, j)["clean"] for k, v in d.items()}
    stable = all(
        evidence[k]
        for k in ("real", "control_both", "control_reader", "control_generator")
    )
    return {
        "presence": evidence,
        "selective": bool(
            stable and not evidence["span_reader"] and evidence["span_generator"]
        ),
        "lost": bool(
            evidence["real"] and not evidence["span_both"] and evidence["control_both"]
        ),
    }


def run(root, out):
    if digest(DOC.with_name("SLT_V24_PATHS.md")) != RULE:
        raise ValueError("contract")
    ext = read(out / "extent.json", EXTENT)["cases"]["M"]
    rows, _, _, test, x, y = inputs(root)
    dec = decoder(root, out, rows, test)
    data = {}
    for tag, folder, pin in [
        ("dense", out, PREVIOUS),
        ("stable", out / "stable", SECOND),
    ]:
        summary = read(folder / "connection_score.json", pin)
        seal = read(folder / "connection_seal.json", summary["seal"])
        path = folder / "residual.safetensors"
        if digest(path) != seal["weights"]:
            raise ValueError("weights")
        w = load_file(str(path))["weights"]
        old = read(folder / "connected.json", seal["predictions"])
        data[tag] = {}
        for k, v in ext.items():
            if not v["emits"]:
                if old[k]["archive"]["real"]["local"]["word"]:
                    raise ValueError("missing")
                data[tag][k] = {}
                continue
            i = int(k)
            data[tag][k] = {}
            for route, bank in [("archive", x), ("native", y)]:
                if i not in bank:
                    continue
                obs = old[k][route]
                seq = bank[i]
                vec = dec.estimate(seq)
                base = obs["real"]["local"]["scores"]

                def decode(a, b, net=dec, weights=w):
                    return net.generate(adapt(a, weights, b))

                answers = {
                    "real": decode(vec, base),
                    "peak": decode(vec, v["views"][route]["peak_static"]["scores"]),
                }
                if answers["real"] != obs["real"]["connected"]:
                    raise ValueError("base")
                for name in ("span", "control"):
                    altered = dec.estimate(hide(seq, v[name]))
                    codes = obs[name]["local"]["scores"]
                    answers[name + "_reader"] = decode(vec, codes)
                    answers[name + "_generator"] = decode(altered, base)
                    answers[name + "_both"] = decode(altered, codes)
                    if answers[name + "_both"] != obs[name]["connected"]:
                        raise ValueError("endpoint")
                data[tag][k][route] = answers
    h = save(out / "paths.json", data)
    stats = {}
    for tag, items in read(out / "paths.json", h).items():
        stats[tag] = {}
        for k, views in items.items():
            j = TARGET.get(int(k))
            if j is None:
                j = ext[k]["base"]["choice"]
            stats[tag][k] = {route: summarize(d, j) for route, d in views.items()}
            print(
                tag,
                k,
                [
                    (
                        route,
                        q["lost"],
                        q["selective"],
                        [z for z, t in q["presence"].items() if t],
                    )
                    for route, q in stats[tag][k].items()
                ],
            )
    print(
        save(
            out / "paths_score.json",
            {
                "contract": RULE,
                "dense": PREVIOUS,
                "stable": SECOND,
                "paths": h,
                "summary": stats,
                "release": False,
            },
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("r24"))
    args = parser.parse_args()
    run(args.root, args.out)
