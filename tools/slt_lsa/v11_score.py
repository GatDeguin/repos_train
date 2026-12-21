"""Score sealed V11 hypotheses and apply the fixed, non-release research gate."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from .transfer import digest
from .v6_score import load
from .v9_data import save
from .v10_diagnose import measure
from .v10_loop import aligned
from .v10_predict import PANELS
from .v10_score import verify
from .v11_predict import VIDEO, freeze, groups
from .v11_roles import MODES
from .v11_surface import surface
from .v11_vision import occurrences


def accuracy(gold, predicted, inventory):
    """Micro counts with a separate multiset for each clip, including repeats."""
    result = {}
    for name, depth, roles, head in (
        ("word", 1, None, False),
        ("role", 2, None, False),
        ("triple", 3, None, False),
        ("linked", 3, None, True),
        ("neg_head", 3, {"neg"}, True),
        ("question", 2, {"question", "question_root"}, False),
        ("subject", 3, {"subject"}, True),
        ("object", 3, {"object"}, True),
        ("quantity", 2, {"quantity"}, False),
        ("referent", 2, {"referent"}, False),
    ):

        def counts(row, depth=depth, roles=roles, head=head):
            return Counter(
                tuple(e[:depth])
                for e in row
                if (roles is None or e[1] in roles) and (not head or e[2])
            )

        pairs = [(counts(g), counts(y)) for g, y in zip(gold, predicted, strict=True)]
        n = sum(x.total() for x, _ in pairs)
        emitted = sum(y.total() for _, y in pairs)
        ok = sum((x & y).total() for x, y in pairs)
        result[name] = {
            "n": n,
            "emitted": emitted,
            "tp": ok,
            "fp": emitted - ok,
            "fn": n - ok,
            "f1": 2 * ok / max(1, n + emitted),
            "complete_nonempty": sum(bool(x) and x == y for x, y in pairs),
        }
    forms = {w for w, r, i in inventory}
    result["possible"] = {
        "known_forms": sum(w in forms for seq in gold for w, _, _ in seq),
        "all_forms_within_length": sum(
            len(seq) <= 32 and all(w in forms for w, _, _ in seq) for seq in gold
        ),
        "all_roles_within_length": sum(
            len(seq) <= 32 and all(e in inventory for e in occurrences(seq))
            for seq in gold
        ),
    }
    return result


def decision(summary):
    tests = {}
    for name in ("test", "unseen"):
        side = summary[name]
        hyp = side["modes"]
        primary = hyp["real"]
        old = side["v10"]
        passed = {
            "pairs": primary["semantic"]["successes"]
            > max(
                0,
                hyp["swap"]["semantic"]["successes"],
                hyp["shuffle"]["semantic"]["successes"],
            ),
            "content": primary["content"] > old["content"],
            "wer": primary["wer"] < old["wer"],
            "bigrams": primary["surface"]["bigram"]
            > max(
                hyp[m]["surface"]["bigram"] for m in ("bag", "availability", "permuted")
            ),
        }
        if name == "test":
            for k, marker in (("neg_head", "neg"), ("q_topic", "complete_question")):
                passed[k] = primary[k]["tp"] > 0
                passed[marker + "_fp"] = primary[marker]["fp"] <= old[marker]["fp"]
        tests[name] = passed
    return {
        "criteria": tests,
        "historical_pass": all(all(d.values()) for d in tests.values()),
        "new_recording": False,
        "release": False,
        "human_evaluation": False,
    }


def evaluate(ref, data, paired):
    streams = {k: [{"text": s, "terminated": True} for s in v] for k, v in data.items()}
    results = measure(ref, streams, paired)
    for k, rows in data.items():
        results[k]["surface"] = surface(ref, rows, paired)
    return results


def panel(a, name, audit, q, old, history, inventory):
    paired = name != "novel"
    if (
        q["keys"] != old["keys"]
        or q["support"] != old["support"]
        or q["samples"] != old["samples"]
        or q["freeze"] != digest(a.out / "frozen.json")
        or set(q["events"]) != set(VIDEO)
        or set(q["modes"]) != set(VIDEO) | {"bag"} | ({"swap"} if paired else set())
        or set(q["assisted"]) != set(MODES)
    ):
        raise ValueError("different inputs or missing conditions")
    rows = aligned(a.csv, audit, "dev" if name.endswith("dev") else "test")
    ref = [r["text"] for r in rows]
    if paired and q["modes"]["swap"] != [
        q["modes"]["real"][i ^ 1] for i in range(len(rows))
    ]:
        raise ValueError("bad swap")
    data = dict(q["modes"])
    data["v10"] = [s["text"] for s in old["modes"]["real"]["outputs"]]
    data["identity"] = ref
    if paired:
        data["inverted"] = [ref[i ^ 1] for i in range(len(ref))]
    data.update({"assisted_" + k: v for k, v in q["assisted"].items()})
    scored = evaluate(ref, data, paired)
    if paired:
        check = scored["identity"]["semantic"]
        if (
            check["successes"] != check["eligible_pairs"]
            or scored["inverted"]["semantic"]["successes"]
        ):
            raise ValueError("broken semantic controls")
    for k in ("content", "wer", "exact_clips", "neg", "complete_question"):
        if scored["v10"][k] != history["conditions"]["real"][k]:
            raise ValueError("historical baseline drift: " + k)
    good = [
        x >= 0.125 and n >= 12 for x, n in zip(q["support"], q["samples"], strict=True)
    ]
    ids = [i for i, t in enumerate(good) if t and (not paired or good[i ^ 1])]
    if ids != history["eligible_indices"]:
        raise ValueError("changed quality mask")
    supported = {}
    if ids:
        subset = {
            k: [data[k][i] for i in ids]
            for k in ("real", "bag", "v10", "shuffle", "availability")
        }
        supported = evaluate([ref[i] for i in ids], subset, paired)
    return {
        "n": len(rows),
        "supported": sum(good),
        "eligible_indices": ids,
        "supported_scores": supported,
        "v10": scored["v10"],
        "modes": {k: scored[k] for k in q["modes"]},
        "assisted": {k: scored["assisted_" + k] for k in MODES},
        "checks": {k: scored[k] for k in ("identity", "inverted") if k in scored},
        "events": {
            k: accuracy(q["reference_events"], v, inventory)
            for k, v in q["events"].items()
        },
    }


def run(a):
    torch.set_num_threads(1)
    root = a.out
    cohorts = groups(a)
    if a.check and any(
        not (root / f).is_file()
        for f in ("model.json", "frozen.json", "summary.json", "decision.json")
    ):
        raise ValueError("missing record")
    freeze(a)
    history = load(a.r10 / "summary.json")
    seals = load(root / "seals.json")
    raw = root / "visual"
    visual = load(raw / "seals.json")
    previous = load(a.r10 / "seals.json")
    inventory = {(w, r, i) for w, r, i, c in load(root / "vision/inventory.json")}
    if any(set(d) != set(PANELS) for d in (seals, visual, previous)):
        raise ValueError("missing panel")
    for name in cohorts:
        filename = name + ".json"
        if (
            digest(root / filename) != seals[name]
            or digest(raw / filename) != visual[name]
        ):
            raise ValueError("unsealed predictions")
    summary = {}
    for name, audit in cohorts.items():
        path = name + ".json"
        q = load(root / path)
        if load(raw / path) != {
            k: v for k, v in q.items() if k not in ("assisted", "reference_events")
        }:
            raise ValueError("visual outputs changed after scoring references")
        old = verify(a.r10, name, audit, previous)
        summary[name] = panel(a, name, audit, q, old, history[name], inventory)
        d = summary[name]["modes"]["real"]
        print(
            name,
            d.get("semantic", {}).get("successes"),
            d["content"],
            d["wer"],
            flush=True,
        )
    save(root / "summary.json", summary)
    outcome = decision(summary)
    outcome["hashes"] = {
        f: digest(root / f)
        for f in ("summary.json", "frozen.json", "seals.json", "visual/seals.json")
    }
    save(root / "decision.json", outcome)
    print(outcome)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("csv", "training", "run9", "r10", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--check", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
