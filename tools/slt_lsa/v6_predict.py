"""Freeze V6 predictions before scoring. Forward functions receive only numeric input."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .model import Predictor
from .train import write
from .transfer import digest
from .units import FEATURES, collate
from .v6 import ARMS, DENSE, SEEDS, Translator
from .v6_inputs import check_groups, load_one, plan


def intervene(data, arm, mode):
    if mode == "real":
        return data
    if mode == "blank":
        return [torch.zeros_like(x) for x in data]
    if arm not in ("B", "C") or mode not in ("cross", "without") or len(data) % 2:
        raise ValueError("invalid intervention")
    lane = slice(-DENSE, None) if arm == "C" else slice(FEATURES, -DENSE)
    out = []
    for j, x in enumerate(data):
        z = x.clone()
        if mode == "without":
            z[:, lane] = 0
        else:
            other = data[j ^ 1][:, lane].float()
            z[:, lane] = F.interpolate(
                other.T[None], size=len(z), mode="linear", align_corners=False
            )[0].T
        out.append(z)
    return out


def infer(model, items):
    result = []
    for j in range(0, len(items), 12):
        batch = items[j : j + 12]
        if isinstance(model, Translator):
            result.extend(model.net.predict(batch, model.vocab))
        else:
            ids, _, _ = model.net.generate(*collate([x[:, :FEATURES] for x in batch]))
            for seq in ids:
                result.append(
                    {
                        "text": model.sp.decode(
                            seq[: seq.index(2)] if 2 in seq else seq
                        ).strip(),
                        "terminated": 2 in seq,
                    }
                )
    return result


def predict(out, prior, items, audit, panel):
    folder = out / panel
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "audit.json", audit)
    for name in ["V5"] + [f"{a}{s}" for s in SEEDS for a in ARMS]:
        path = prior / "units5" if name == "V5" else out / name
        model = Predictor(path) if name == "V5" else Translator(path)
        if name != "V5" and (
            model.config["arm"] + str(model.config["seed"]) != name
            or model.config["manifest"] != digest(out / "training.json")
        ):
            raise ValueError("wrong checkpoint")
        captures = {}
        for mode in (
            ["real", "blank"]
            if name[0] not in "BC"
            else ["real", "blank", "cross", "without"]
        ):
            captures[mode] = infer(model, intervene(items, name[0], mode))
        captures["swap"] = [captures["real"][j ^ 1] for j in range(len(items))]
        obj = {
            "name": name,
            "model": digest(path / "adapter.safetensors"),
            "audit": digest(folder / "audit.json"),
            "outputs": captures,
        }
        dest = folder / (name + ".json")
        if dest.exists() and json.loads(dest.read_bytes()) != obj:
            raise ValueError("changed predictions")
        write(dest, obj)
        print(panel, name, len(items), digest(dest), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("prior", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--wait", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    groups = plan(a.csv, a.root, a.prior)
    prior = json.loads((a.prior / "units5/training.json").read_bytes())
    seen = [prior]
    for group in ["dev", "test"]:
        items, audit = map(
            list,
            zip(*(load_one(a.root, r, a.wait) for r in groups[group]), strict=True),
        )
        seen.append(audit)
        check_groups(seen, prior=True)
        deadline = time.monotonic() + a.wait
        while (
            not (a.out / f"C{SEEDS[-1]}" / "model.json").exists()
            and time.monotonic() < deadline
        ):
            time.sleep(1)
        predict(a.out, a.prior, items, audit, group)


if __name__ == "__main__":
    main()
