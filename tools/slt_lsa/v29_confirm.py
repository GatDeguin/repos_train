"""Verify MP4 repeats and reversals separately from interventions in feature space."""

from hashlib import sha256
from pathlib import Path

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v26_data import verify
from .v29_cross import OPEN_E
from .v29_data import data
from .v29_model import agree
from .v29_observed import Viewed
from .v29_probe import active
from .v29_score import refs, tally

DECISION = "f9d5e499c242730cc711f606ce590235ef9b02c362c47fdc3f6586d45dba14e8"


def verify_raw(root):
    dec = read(root / "r29/decision.json", DECISION)
    r = refs(root)
    verify(r == dec["references"])
    p = read(root / "r29/open_e.json", OPEN_E)["pred"]["E"]
    measurements = {"peak": [], "elsewhere": []}
    files = {}

    def fetch(path):
        h = digest(root / path)
        files[path] = h
        return read(root / path, h)

    for k, pair in data(root, tuple(r)).items():
        rec = fetch(f"lab29/{k}.json")
        ref = fetch(f"pixel29e/{k}_0.json")
        verify(rec["frames"] == ref["n"] and rec["mp4"] == ref["sha"])
        for v, x in zip(rec["tracks"], pair, strict=True):
            verify(
                v["identical"]
                and v["fresh"]
                == v["cached"]
                == sha256(x.astype("f2").tobytes()).hexdigest()
            )
        base = p[k + "_first"]
        a = base[0]["span"][0]
        bank = [Viewed(x[:75]) for x in pair]
        opts = []
        for j in range(max(e["welcome"][1] for e in base), 67):
            if any(j < e["span"][1] and j + 9 > e["span"][0] for e in base):
                continue
            if not all(x.hands[1][2][j : j + 9].sum() >= 7 for x in bank):
                continue
            cost = sum(
                abs(active(x, j, j + 9)[0] - active(x, a, a + 9)[0]) for x in bank
            )
            opts.append((cost, j))
        for t, c in [("peak", a), ("elsewhere", min(opts)[1])]:
            q = fetch(f"pixel29raw/{k}_{t}.json")
            verify(
                q["sha"] == ref["sha"] and q["shift"] == 0 and q["n"] == rec["frames"]
            )
            verify(q["reversed"] == [c * 2, c * 2 + 18] and q["eligible"] == len(opts))
            verify(q["said"] == agree(q["routes"]))
            measurements[t].append((r[k], q["said"]))
    return save(
        root / "r29/confirmation.json",
        {
            "decision": DECISION,
            "files": files,
            "reversal": {k: tally(v) for k, v in measurements.items()},
            "new_positive_recordings": 0,
            "release": False,
        },
    )


if __name__ == "__main__":
    print(verify_raw(Path(".")))
