"""Require a complete ledger of this research cycle. Never return a subtitle."""

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v24_extent import PARENT
from .v24_paths import PREVIOUS, SECOND
from .v24_score import TARGET, verify
from .v24_stability import counts

PATHS = "6a7e22a8bfba5ecef4e5e0b781274f9c7b0115ed39ab3917b4186538492c6551"
JACK = "d44224834b47f3eca581f95e4b96f431387c095bda2e1919489ca229b0bf5f52"


def guard(root, out):
    *_, transfer = verify(root, out)
    base = read(out / "report.json", PARENT)
    if transfer != base["transfer"] or base["decision"]["release"]:
        raise ValueError("wrong parent")
    jack = read(out / "jack.json", JACK)
    read(out / "jack_raw.json", jack["raw"])
    paths = read(out / "paths_score.json", PATHS)
    read(out / "paths.json", paths["paths"])
    result = {}
    for model, folder, h in [
        ("dense", out, PREVIOUS),
        ("stable", out / "stable", SECOND),
    ]:
        score = read(folder / "connection_score.json", h)
        seal = read(folder / "connection_seal.json", score["seal"])
        data = read(folder / "connected.json", seal["predictions"])
        if (
            digest(folder / "residual.safetensors") != seal["weights"]
            or score["release"]
            or seal["release"]
        ):
            raise ValueError("invalid connection")
        stats = score["detail"]
        stable = 0
        strict = 0
        selective = 0
        for i, j in TARGET.items():
            k = str(i)
            stable += all(z["connected"]["items"][k]["clean"] for z in stats.values())
            strict += all(
                counts(z["real"]["connected"], j)["single"] for z in data[k].values()
            )
            p = paths["summary"][model][k]
            selective += len(p) == 2 and all(z["selective"] for z in p.values())
        archive = stats["archive"]["connected"]
        result[model] = {
            "mentioned_both": stable,
            "single_both": strict,
            "selective_both": selective,
            "false_46": len(archive["false"]),
            "hours": archive["hours"],
            "exact": archive["all"]["exact_clips"],
        }
    status = {
        "release": False,
        "subtitle": None,
        "human_validation": False,
        "independent": False,
        "paths": PATHS,
        "jack": JACK,
        "parent": PARENT,
        "results": result,
        "next": "seek_fixed_referent_and_unit_binding",
    }
    print(result)
    print(save(out / "decision.json", status))
