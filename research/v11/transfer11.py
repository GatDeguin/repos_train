"""Replay a fixed TRAIN-only dependency network on previously recorded visual events."""

import argparse
from pathlib import Path

import links11 as l
import torch
from slt_lsa.transfer import digest
from slt_lsa.v6_score import load
from slt_lsa.v9_data import save
from slt_lsa.v10_loop import aligned
from slt_lsa.v11 import Realizers
from slt_lsa.v11_predict import groups
from slt_lsa.v11_realizer import PROTOCOL
from slt_lsa.v11_score import accuracy, evaluate

OUT = Path("transfer11")
MODES = ("real", "availability", "permuted", "shuffle", "blank")


def gate(summary):
    result = {}
    for name in ("test", "mp4", "unseen"):
        m = summary[name]["modes"]
        x = m["real"]
        base = m["frequency"]
        checks = {
            "pairs": x["semantic"]["successes"]
            > max(d["semantic"]["successes"] for k, d in m.items() if k != "real"),
            "wer": x["wer"] < base["wer"],
            "bigram": x["surface"]["bigram"] > base["surface"]["bigram"],
            "neg": x["neg"]["fp"] <= base["neg"]["fp"],
            "question": x["complete_question"]["fp"] <= base["complete_question"]["fp"],
        }
        if name != "unseen":
            checks.update({k: x[k]["tp"] > 0 for k in ("neg_head", "q_topic")})
        result[name] = checks
    return {
        "checks": result,
        "keep_visual": all(all(q.values()) for q in result.values()),
        "release": False,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    a.csv = l.CSV
    a.training = l.MANIFEST
    a.run9 = Path("run9")
    a.r10 = Path("r10")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    paths = groups(a)
    paths["mp4"] = paths["test"]
    model = Realizers(l.BASE)
    cfg = load(l.ROOT / "plan.json")
    card = load(l.ROOT / "model.json")
    l.need(
        card["plan"] == digest(l.ROOT / "plan.json")
        and card["sha"] == digest(l.WEIGHT)
        and cfg["realizers"] == model.cards
        and cfg["script"] == digest(Path(l.__file__))
        and digest(l.ROOT / "PROTOCOL.md") == cfg["protocol"],
        "changed weights or inputs",
    )
    seals = load(l.BASE / "visual/seals.json")
    pix = Path("pixels11")
    seals["mp4"] = load(pix / "summary.json")["predictions"]
    inventory = {(w, r, i) for w, r, i, _ in load(l.BASE / "vision/inventory.json")}
    if not a.check:
        OUT.mkdir(exist_ok=True)

    def archive(name, value):
        f = OUT / (name + ".json")
        if a.check:
            l.need(load(f) == value, "different " + name)
        else:
            save(f, value)
        return digest(f)

    archive(
        "plan",
        {
            "protocol": digest(PROTOCOL.parent / "v11/SLT_V11_TRANSFER.md"),
            "weights": card["sha"],
            "model": model.cards,
            "seals": seals,
            "code": digest(Path(__file__)),
            "release": False,
        },
    )
    hashes = {}
    for name, records in paths.items():
        f = (
            pix / "predictions.json"
            if name == "mp4"
            else l.BASE / "visual" / (name + ".json")
        )
        l.need(digest(f) == seals[name], "unsealed source")
        d = load(f)
        keys = [r["key"] for r in records]
        order = [r["key"] for r in d["observations"]] if name == "mp4" else d["keys"]
        l.need(order == keys, "row mismatch")
        ev = {}
        modes = {"frequency": d["modes"]["real"]}
        for k in MODES:
            bags = [l.unordered(seq) for seq in d["events"][k]]
            z = l.predict(cfg["vocabulary"], bags[::-1] if a.check else bags, a.check)
            events = z[::-1] if a.check else z
            l.need([l.unordered(e) for e in events] == bags, "word or role drift")
            ev[k] = events
            modes[k] = model.generate(events)
        if name != "novel":
            modes["swap"] = [modes["real"][i ^ 1] for i in range(len(keys))]
        hashes[name] = archive(
            name, {"source": seals[name], "events": ev, "modes": modes}
        )
    archive("seals", hashes)
    summary = {}
    for name, records in paths.items():
        f = OUT / (name + ".json")
        l.need(digest(f) == hashes[name], "changed outputs")
        result = load(f)
        base = "test" if name == "mp4" else name
        gold = l.BASE / (base + ".json")
        l.need(digest(gold) == load(l.BASE / "seals.json")[base], "unsealed references")
        rows = aligned(a.csv, records, "dev" if name.endswith("dev") else "test")
        metrics = evaluate([r["text"] for r in rows], result["modes"], name != "novel")
        l.need(
            abs(metrics["real"]["content"] - metrics["frequency"]["content"]) < 1e-12,
            "unexpected word change",
        )
        reference = load(gold)["reference_events"]
        meta = accuracy(reference, result["events"]["real"], inventory)
        summary[name] = {"modes": metrics, "events": meta}
        x = metrics["real"]
        print(
            name,
            x["surface"]["bigram"],
            x["wer"],
            x.get("semantic", {}).get("successes"),
            x["neg"]["fp"],
            x["complete_question"]["fp"],
            meta["linked"]["tp"],
            flush=True,
        )
    archive("summary", summary)
    result = gate(summary)
    archive("decision", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
