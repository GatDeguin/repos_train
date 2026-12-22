"""Additional held recording checks. Short overlapping windows are not independent trials."""

from pathlib import Path

from .v21_data import save
from .v29_data import STUDY, TEST, UNSEEN, data
from .v29_discriminative import decide, predict, restore_e
from .v29_observed import Viewed

FIT_E = "49ceeddc7a3126e0433399f0948084c67f45eb286559421698f5e2613f503468"


def scan(root):
    m = restore_e(root, FIT_E)
    out = {}
    for k, p in data(root, TEST + STUDY + UNSEEN).items():
        windows = {}
        for a in range(75, min(map(len, p)) - 74, 10):
            ps = [decide(*m, Viewed(x[a : a + 75])) for x in p]
            windows[str(2 * a)] = [v["said"] for v in ps]
        out[k] = {"duration": sum(map(len, p)) / 25, "calls": windows}
    return save(root / "r29/scan_E.json", out)


if __name__ == "__main__":
    print(predict(Path("."), FIT_E), flush=True)
    print(scan(Path(".")))
