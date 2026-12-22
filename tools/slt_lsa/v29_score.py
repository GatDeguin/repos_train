"""Compare sealed decisions with published words. No access to queries during fitting."""

from pathlib import Path

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v29_cross import OPEN_E, SCAN_E
from .v29_data import CAPTIONS, STUDY, TEST, UNSEEN, inspect, words
from .v29_discriminative import OPEN_D, SCAN_D
from .v29_model import agree
from .v29_motion import OPEN
from .v29_observed import OPEN_B
from .v29_probe import OPEN_C


def edits(a, b):
    a = words(a).split()
    b = words(b).split()
    row = list(range(len(b) + 1))
    for i, t in enumerate(a, 1):
        prev = row
        row = [i]
        for j, u in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (t != u)))
    return row[-1]


def tally(pairs):
    tok = sum(len(words(x).split()) for x, y in pairs)
    return {
        "queries": len(pairs),
        "emitted": sum(bool(y) for x, y in pairs),
        "correct": sum(words(y) == words(x) for x, y in pairs),
        "wrong": sum(bool(y) and words(y) != words(x) for x, y in pairs),
        "wer": sum(edits(x, y) for x, y in pairs) / tok,
    }


def refs(root):
    old = read(
        root / "lab27/fresh.json",
        "3049c49fb033930bdeac1407227c4b1881e3438b2367779100237c4dcdad48d8",
    )["rows"]
    ref = {k: words(old[k + "a"]["text"]) for k in STUDY}
    ref.update(
        {
            r["source"]: words(r["text"])
            for r in read(root / "par29/confirmed.json", CAPTIONS)
            if r["source"] in TEST
        }
    )
    return ref


def vote(v):
    return v[0] if v[0] == v[1] else ""


def controls(rows, keys):
    other = [k + "_first" for k in UNSEEN] + [
        k + "_" + str(i) for k in keys for i in range(4)
    ]
    destructive = [
        k + "_" + c for k in keys for c in ("blank", "static", "reverse", "shuffle")
    ]
    return {
        key: {"n": len(seq), "emissions": [k for k in seq if agree(rows[k])]}
        for key, seq in [("other", other), ("ablated", destructive)]
    }


def table(rows, r):
    keys = tuple(k for k in r if k + "_first" in rows)
    out = controls(rows, keys if all(k + "_0" in rows for k in keys) else TEST)
    for label, group, ending in [
        ("primary", TEST, "first"),
        ("history", STUDY, "first"),
        ("short", TEST, "tight"),
    ]:
        if group[0] + "_" + ending not in rows:
            continue
        out[label] = {
            field: tally([(r[k], agree(rows[k + "_" + ending], field)) for k in group])
            for field in ("candidate", "said")
        }
    return out


def scan(v, step, keys):
    windows = [
        p for k in keys for t, p in v[k]["calls"].items() if (int(t) - 150) % step == 0
    ]
    return {
        "windows": len(windows),
        "recordings": len(keys),
        "route_emissions": sum(bool(s) for p in windows for s in p),
        "consensus": sum(bool(vote(p)) for p in windows),
        "seconds_after_intro": round(sum(v[k]["duration"] - 6 for k in keys), 3),
    }


def score(root):
    _, sources = inspect(root)
    r = refs(root)
    out = {
        "references": r,
        "panels": {},
        "scans": {},
        "pixels": {},
        "probes": {},
        "status": "exploratory",
        "human_validation": False,
        "release": False,
    }
    old = read(
        root / "r28/open.json",
        "657db9bf5aaba716ba8aa127669e9def3ef51a3149412e7e5c5df222771a8847",
    )["pred"]
    out["prior_rejection"] = {k: old[k + "a"]["original"]["G"] for k in TEST}
    for file, stamp in zip(
        ("open", "open_b", "open_c", "open_d", "open_e"),
        (OPEN, OPEN_B, OPEN_C, OPEN_D, OPEN_E),
        strict=True,
    ):
        p = read(root / f"r29/{file}.json", stamp)
        verify(p["reverse_order"])
        for name, rows in p["pred"].items():
            out["panels"][name] = table(rows, r)
    scans = {
        "A": "d2edf76aaed531885578039747a39b78801de3b02c926af77e86db540b18c087",
        "B": "75ba2011da8e20051bede59ec340d1a4e249936bfc6162c4e6e288203c3a684c",
        "C": "567b43fc6078bf4cec28c4176e225890648f157146c82beaaa60c55a6c802b80",
        "D": SCAN_D,
        "E": SCAN_E,
    }
    for key, stamp in scans.items():
        v = read(root / f"r29/scan_{key}.json", stamp)
        out["scans"][key] = {"same": scan(v, 100, TEST + UNSEEN)}
        if key in ("D", "E"):
            for interval in (20, 100):
                out["scans"][key][str(interval)] = scan(
                    v, interval, TEST + STUDY + UNSEEN
                )
    for key, folder, stamp, shifts in [
        ("D", "pixel29", OPEN_D, (16,)),
        ("E", "pixel29e", OPEN_E, (16, 24)),
    ]:
        pred = read(root / f"r29/open_{key.lower()}.json", stamp)["pred"][key]
        variants = {}
        for k in r:
            for dx in [0] + [s * j for s in shifts for j in (1, -1)]:
                path = root / f"{folder}/{k}_{dx}.json"
                record = read(path, digest(path))
                verify(
                    record["sha"] == sources[k]["source"]
                    and record["n"] == sources[k]["frames"]
                    and record["shift"] == dx
                )
                verify(
                    record["research_only"]
                    and record["said"] == agree(record["routes"])
                )
                if not dx:
                    verify(pred[k + "_first"] == record["routes"])
                else:
                    variants[k, dx] = record["said"]
        out["pixels"][key] = {
            group: tally([(r[k], s) for (k, dx), s in variants.items() if k in keys])
            for group, keys in [("test", TEST), ("history", STUDY)]
        }
    rows = read(
        root / "r29/cross.json",
        "15c07f890dc2637e52c5c6bc186e29078119ef705df030ff1a5b83543a21b762",
    )
    for name, v in rows.items():
        a, b = name.split("_")
        verify(a != b and a in r and b in r)
        out["probes"][name] = {
            method: agree([q["effects"][method] for q in v])
            for method in v[0]["effects"]
        }
    for mode in ("motion", "paste", "control", "off_donor"):
        out[mode] = tally(
            [(r[k.split("_")[1]], v[mode]) for k, v in out["probes"].items()]
        )
    extra = read(
        root / "r29/strict.json",
        "e890ce8f857195b5899b730471adcabd7ceda7f17f4448106d5031a8c6a906f1",
    )
    out["specificity"] = {
        mode: tally(
            [(r[k], vote(q[mode])) for k, v in extra.items() for q in v.values()]
        )
        for mode in ("motion", "reverse", "shuffle")
    }
    lat = read(
        root / "r29/latency.json",
        "6e2eb742a3f6463697cb55fcb39f4cb7e6db974cf317391c1632a636ff107881",
    )
    out["extra_frames"] = {
        k: min((int(i) for i, s in v.items() if s == r[k]), default=None)
        for k, v in lat.items()
    }
    return save(root / "r29/decision.json", out)


if __name__ == "__main__":
    print(score(Path(".")))
