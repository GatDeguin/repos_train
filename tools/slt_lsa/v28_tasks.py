"""Disjoint recording groups and weak intervals. Used by fitting and final scoring only."""

from .v15_text_score import read
from .v26_data import verify

P, C = "Pampa Linda", "Cerro Tronador"
N, L = "Nahuel Huapi", "Lanín"
E, F = "El Calafate", "Tierra del Fuego"
NEW = ("lo2", "lo3", "lo4", "na9", "ti1", "ti2", "ti3", "ti4")
OLD = (
    "ig0",
    "ig1",
    "ig2",
    "ig3",
    "lo0",
    "lo1",
    "lo5",
    "ti0",
    *[f"na{i}" for i in range(9)],
)
SUPPORT = {
    "sites": {P: [("na3", 2401, 2678)], C: [("na3", 91, 314)]},
    "inverse": {P: [("na1", 28, 113)], C: [("na2", 28, 92)]},
    "parks": {
        N: [("na0", 0, 170), ("na4", 1936, 2180), ("na5", 2563, 2772)],
        L: [("na0", 1919, 2182)],
    },
    "transfer": {
        E: [("lo1", 798, 1012), ("lo1", 2365, 2597), ("lo1", 3104, 3279)],
        F: [("ti0", 2, 177), ("ti0", 2837, 3069)],
    },
    "focused": {
        E: [("lo1", 930, 994), ("lo1", 3268, 3326)],
        F: [("ti0", 54, 118), ("ti0", 2914, 2986)],
    },
}
DEV = {
    "sites": [
        ("na1", 1420, 1596, P),
        ("na1", 1596, 1725, C),
        ("na1", 2446, 2568, P),
        ("na2", 2282, 2454, C),
        ("na2", 1846, 2028, C),
        ("na1", 0, 87, P),
        ("na2", 0, 44, C),
        ("na1", 1160, 1305, C),
    ],
    "inverse": [("na3", 91, 214, C), ("na3", 2401, 2578, P)],
    "parks": [
        ("na7", 1081, 1193, L),
        ("na7", 1193, 1301, N),
        ("na8", 1003, 1206, N),
        ("na8", 1206, 1374, L),
    ],
}


def external(root):
    rows = read(
        root / "reject28/interior.json",
        "30c9d84957e8089d88f990cbcfd937e83d6aaeb9e604cfcb072c6615e7428cc9",
    )
    out = [
        (r["source"], *r["frames"], r["place"]) for r in rows if r["place"] in (E, F)
    ]
    verify(len(out) == 4 and len({x[0] for x in out}) == 3)
    return out


def config(mode):
    groups = SUPPORT[mode]
    train = sorted({s for g in groups.values() for s, a, b in g} | {"na6"})
    cal = (
        ["na4", "lo1", "ti0"]
        if mode in ("sites", "inverse")
        else ["lo1", "ti0"]
        if mode == "parks"
        else ["na0", "na1", "na2", "na3", "na4", "na5", "na7", "na8"]
    )
    test = sorted({t[0] for t in DEV.get(mode, [])})
    verify(
        len(set(train + cal + test + list(NEW))) == len(train + cal + test + list(NEW))
    )
    return train, cal, test


def interval(r, rows, delay):
    """Disjoint scoring by center even for adjacent captions. Never used for finding peaks."""
    k, a, b, _ = r
    if not delay:
        return a, b
    s, t = a + 50, b + 100
    for j, m, n, _ in rows:
        if j != k:
            continue
        if b <= m:
            t = min(t, (m + 50 + b + 100) // 2)
        if a >= n:
            s = max(s, (n + 100 + a + 50) // 2)
    verify(t > s)
    return s, t
