"""Additional held recording checks. Short overlapping windows are not independent trials."""

from pathlib import Path

from .v21_data import save
from .v29_data import STUDY, TEST, UNSEEN, data
from .v29_observed import Viewed
from .v29_tail import decide, predict, restore_d

FIT_D = "ec91887c9747adc976681570b55b24b1a9366410f9092abb64a3475483c91c8d"


def scan(root):
    m = restore_d(root, FIT_D)
    out = {}
    for k, p in data(root, TEST + STUDY + UNSEEN).items():
        windows = {}
        for a in range(75, min(map(len, p)) - 74, 10):
            ps = [decide(*m, Viewed(x[a : a + 75])) for x in p]
            windows[str(2 * a)] = [v["said"] for v in ps]
        out[k] = {"duration": sum(map(len, p)) / 25, "calls": windows}
    return save(root / "r29/scan_D.json", out)


if __name__ == "__main__":
    print(predict(Path("."), FIT_D), flush=True)
    print(scan(Path(".")))
