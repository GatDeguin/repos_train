"""Freeze V10 before using confirmation data. Replay with different batch order."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .corpus import sha
from .transfer import digest
from .v6 import SEEDS
from .v6_inputs import check_groups
from .v6_score import load
from .v7_score import KEYS
from .v9_data import save
from .v9_reserve import RESERVE_SHA as PROSPECT
from .v10 import Translator, ensemble, get_net, nuisance_scores, ridge, transform
from .v10_direct import Direct
from .v10_loop import (
    BUDGETS,
    CONTRACT,
    accept,
    cohort,
    design,
    packed,
    prepare,
    targets,
)
from .v10_operator import Specialist
from .v10_repair import Repair
from .v10_reserve import RESERVE_SHA

PANELS = {
    **KEYS,
    "unseen": "9a6bf1e21950d61d38028fb8ec43633d333ea7ce1c8b017ab179b06b79b6bedb",
    "prospect": PROSPECT,
    "novel": RESERVE_SHA,
}
MODES = ("real", "blank", "static", "reverse", "shuffle", "trim", "no_hands", "no_face")
DIGEST_RESERVE = "a90909f54ad3099166ab917d9a0caa1dc6caa151143a3663d69cbd1569529363"


def panels(a):
    if digest(a.out / "reserve.json") != DIGEST_RESERVE:
        raise ValueError("new reserve drift")
    idx = load(a.run9 / "summary.json")
    groups = {}
    for k, h in PANELS.items():
        if k == "novel":
            audit = load(a.out / "reserve.json")
        else:
            data = load(a.run9 / k / "audit.json")
            label = k + "_filtered" if k in KEYS else k
            audit = [data[i] for i in idx[label]["indices"]]
        if sha("".join(row["key"] for row in audit).encode()) != h:
            raise ValueError("unexpected cohort " + k)
        if k != "novel" and any(
            d["episode"] != audit[i ^ 1]["episode"] for i, d in enumerate(audit)
        ):
            raise ValueError("cross-episode pair")
        groups[k] = audit
    return groups


def verify_decisions(out, s):
    best = None
    if not 1 <= len(s["events"]) <= len(BUDGETS):
        raise ValueError("empty search")
    for j, event in enumerate(s["events"]):
        trials = event["trials"]
        if (
            event["level"] != BUDGETS[j]
            or event != load(out / f"decision-{BUDGETS[j]}.json")
            or [q["arm"] for q in trials]
            != (["mil", "pool"] if best is None else [best["arm"]])
        ):
            raise ValueError("level changed")
        for trial in trials:
            if trial["metrics"] != load(out / trial["name"] / "dev.json")["metrics"]:
                raise ValueError("metric drift")
        winner = max(trials, key=lambda q: q["metrics"]["words"]["score"])
        promote = accept(best["metrics"] if best else None, winner["metrics"])
        if promote:
            best = winner
        if event["retained"] != promote or best["name"] != event["incumbent"]:
            raise ValueError("selection drift")
    if best != s["selected"] or s["protocol"] != digest(
        Path(__file__).resolve().parents[2] / "research" / CONTRACT
    ):
        raise ValueError("changed selection or contract")


def freeze(a, pilot=False):
    root = a.out
    s = load(root / "selected.json")
    verify_decisions(root, s)
    b = s["selected"]["budget"]
    tasks, concepts, v9 = design(a)
    selected = cohort(tasks, v9, b)
    rows, _, audit = prepare(a, selected, v9, {})
    f = root / f"train-{b}.json"
    if load(f) != audit or digest(f) != s["train"]:
        raise ValueError("changed adjustment data")
    groups = panels(a)
    check_groups(
        [
            [
                {
                    "key": d["key"],
                    "episode": d["episode"],
                    "pose": d["pose"],
                    "video": v9.get(d["key"], {}).get("video", ""),
                }
                for d in audit
            ],
            groups["dev"] + groups["fresh_dev"],
            groups["test"]
            + groups["fresh_test"]
            + groups["unseen"]
            + groups["prospect"]
            + groups["novel"],
        ],
        prior=True,
    )
    if {d["episode"] for qa in groups.values() for d in qa} & {
        sha(r["video_ref"].encode()) for r, _ in tasks
    }:
        raise ValueError("language data overlaps evaluation")

    def iterator():
        for d in audit:
            k = d["key"]
            if k in v9:
                yield packed(a.data, v9[k])
            else:
                with np.load(a.poses / "train" / (k + ".npz"), allow_pickle=False) as z:
                    yield z["x"]

    y = targets(rows, concepts)
    state = ridge(iterator(), y)
    path = root / "availability.safetensors"
    if path.exists():
        prior = load_file(str(path))
        if any(not torch.equal(prior[k], t) for k, t in state.items()):
            raise ValueError("nuisance baseline changed")
    else:
        save_file(state, str(path))
    save(
        root / "frozen.json",
        {
            "selected": s["selected"],
            "selection": digest(root / "selected.json"),
            "language": digest(root / "language/model.json"),
            "availability": digest(path),
            "operator": digest(root / "operator/model.json"),
            "direct": digest(root / "direct/model.json"),
            **({} if pilot else {"repair": digest(root / "repair/selection.json")}),
            "modes": list(MODES),
            "panels": PANELS,
            "aggregation": "mean corrected logits across three predetermined seeds",
        },
    )
    save(
        root / "model.json",
        {"version": 10, "release": False, "freeze": digest(root / "frozen.json")},
    )
    print("frozen", digest(root / "frozen.json"), flush=True)


def modal(model, z):
    return {"logits": z.tolist(), "outputs": model.language.generate(z)}


def batch_outputs(xs, p, root, models):
    trans, aux, shuffled, meta, direct = models
    modes = {}
    extra = {}
    op = {}
    for m in MODES:
        changed = [transform(x, m) for x in xs]
        seeds = trans.detect(changed)
        logits = seeds.mean(0)
        modes[m] = modal(trans, logits)
        if m == "real":
            each = {str(s): modal(trans, z) for s, z in zip(SEEDS, seeds, strict=True)}
            for tag, z in (
                ("availability", nuisance_scores(meta, xs)),
                ("permuted", ensemble([shuffled], xs)[0]),
                ("prior", trans.language.net.prior[None].expand(len(xs), -1)),
            ):
                modes[tag] = modal(trans, z)
            scores = aux.predict_all(xs)
            op["real"] = scores[aux.chosen].tolist()
            op["availability"] = scores["availability"].tolist()
            op["scrambled"] = scores["scrambled"].tolist()
            mixed = logits.clone()
            mixed[:, :2] = torch.as_tensor(scores[aux.chosen], dtype=torch.float32)
            extra["operator"] = trans.language.generate(mixed)
        if m in ("real", "static", "reverse", "shuffle", "trim", "blank"):
            extra["direct_" + m] = direct.generate(changed)
            if m != "real":
                op[m] = aux.predict(changed).tolist()
    if p != "novel":
        modes["swap"] = {
            k: [vals[j ^ 1] for j in range(len(xs))]
            for k, vals in modes["real"].items()
        }
    if "repair" in load(root / "frozen.json"):
        repair = Repair(root / "repair", trans.language)
        blank = torch.tensor(modes["blank"]["logits"])
        for m in ("real", "blank", "static", "shuffle", "reverse", "trim"):
            extra["repair_" + m] = repair.generate(
                torch.tensor(modes[m]["logits"]), blank
            )
        if p != "novel":
            extra["repair_swap"] = [extra["repair_real"][j ^ 1] for j in range(len(xs))]
    return {
        "modes": modes,
        "seeds": each,
        "specialist": op,
        "secondary": extra,
        "frozen": digest(root / "frozen.json"),
    }


def networks(root):
    trans = Translator(root)
    cfg = load(root / "frozen.json")
    if "repair" in cfg and digest(root / "repair/selection.json") != cfg["repair"]:
        raise ValueError("repair drift")
    for k in ("operator", "direct"):
        if digest(root / k / "model.json") != cfg[k]:
            raise ValueError("wrong extra model")
    if digest(root / "availability.safetensors") != cfg["availability"]:
        raise ValueError("control mismatch")
    return (
        trans,
        Specialist(root / "operator"),
        get_net(root, "permuted", len(trans.concepts), trans.selection),
        load_file(str(root / "availability.safetensors")),
        Direct(root / "direct"),
    )


def verify_media(root, audit):
    xs = []
    for r in audit:
        for field, folder, ext in (
            ("video", "rgb", ".mp4"),
            ("pose", "pose", ".pose"),
            ("source", "features", ".npz"),
        ):
            if digest(root / folder / (r["key"] + ext)) != r[field]:
                raise ValueError("changed evidence")
        xs.append(packed(root, r))
    return xs


def replay(q, xs, models):
    m, aux, _, _, direct = models

    def check(z, v, ix):
        expected = torch.tensor([v[j] for j in ix], dtype=torch.float64)
        observed = torch.as_tensor(z, dtype=torch.float64)
        if expected.shape != observed.shape or not torch.allclose(
            observed, expected, rtol=1e-5, atol=1e-5
        ):
            raise ValueError("score drift in reordered batches")

    for i in range(0, len(xs), 7):
        ix = list(range(len(xs) - 1 - i, max(-1, len(xs) - 1 - i - 7), -1))
        batch = [xs[j] for j in ix]
        scores = m.detect(batch)
        for seed, z in zip(SEEDS, scores, strict=True):
            check(z, q["seeds"][str(seed)]["logits"], ix)
        check(scores.mean(0), q["modes"]["real"]["logits"], ix)
        ops = aux.predict_all(batch)
        for k in ("real", "availability", "scrambled"):
            check(ops[aux.chosen if k == "real" else k], q["specialist"][k], ix)
        if not (
            batch
            and m.language.generate(scores.mean(0))
            == [q["modes"]["real"]["outputs"][j] for j in ix]
            and direct.generate(batch) == [q["secondary"]["direct_real"][j] for j in ix]
        ):
            raise ValueError("prediction replay mismatch")


def main():
    p = argparse.ArgumentParser()
    for k in ("csv", "v8", "run9", "data", "poses", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--freeze-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if not a.replay:
        freeze(a)
    if a.freeze_only:
        return
    models = networks(a.out)
    seals = {}
    for name, audit in panels(a).items():
        file = a.out / (name + ".json")
        xs = verify_media(a.data, audit)
        keys = [r["key"] for r in audit]
        if a.replay:
            if digest(file) != load(a.out / "seals.json")[name]:
                raise ValueError("bad seal")
            q = load(file)
            if q["keys"] != keys or q["frozen"] != digest(a.out / "frozen.json"):
                raise ValueError("panel changed")
            replay(q, xs, models)
        else:
            result = batch_outputs(xs, name, a.out, models)
            result["keys"] = keys
            result["support"] = [float(x[:, 421:463].astype("f").mean()) for x in xs]
            result["samples"] = list(map(len, xs))
            save(file, result)
        seals[name] = digest(file)
        print(
            "replay" if a.replay else "sealed", name, len(xs), seals[name], flush=True
        )
    save(a.out / "seals.json", seals)


if __name__ == "__main__":
    main()
