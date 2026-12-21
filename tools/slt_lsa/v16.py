"""Private V16 diagnostic for previously admitted tracks only. Never emit text."""

import argparse
import json
from pathlib import Path

import numpy as np
import sentencepiece as sp
import torch
from safetensors.torch import load_file

from .transfer import digest
from .v13_data import AXES, verified_json
from .v13_train import configure
from .v14 import abstain, screened
from .v14_data import load_pose
from .v15 import quality
from .v15_model import extract
from .v15_text import SEEDS as TEXT_SEEDS
from .v15_text import Generator, normalize
from .v15_train import SOURCE
from .v16_infer import get_card
from .v16_model import SEEDS, geometry, infer
from .v16_train import DEV, trained

FIT = "9d3cdc3260eed241a7eeca4c7571b4a6cf22a438b145a0db28c0e666d9f8fda0"
TRAIN_SEAL = "1e9c193c8c4441184083489eaa3582e5e564f68933e94a44e622dbba1d05edfd"


def lookup(root, field, value):
    options = []
    for tag, name, stamp in (("train", "r14", SOURCE), ("dev", "held15", DEV)):
        manifest = verified_json(root / name / "data.json", stamp)
        area = root / ("work" if tag == "train" else "held15")
        review = verified_json(
            area / "review.json",
            manifest["review"] if tag == "train" else manifest["inputs"]["review.json"],
        )
        for item in manifest["clips"]:
            if item[field] == value and review[item["key"]]["ok"] is True:
                options.append((tag, item))
    return options[0] if len(options) == 1 else None


class Probe:
    """Keep the visual classifier and the separate BPE generator isolated."""

    def __init__(self, root):
        configure()
        self.root = root
        self.folds = {}
        self.generator = None

    def fold(self, j):
        if j not in self.folds:
            area = self.root / "r16"
            card_path = area / f"fold{j}"
            seal = verified_json(area / "train_seal.json", TRAIN_SEAL)
            if seal["release"] or digest(card_path / "card.json") != seal["cards"][j]:
                raise ValueError("classifier changed")
            rows = verified_json(self.root / "r14/data.json", SOURCE)["clips"]
            card = get_card(card_path, rows, j)
            nets = [
                trained(
                    card_path / f"real-{seed}.safetensors",
                    "real",
                    len(card["vocab"]) + 2,
                )
                for seed in SEEDS
            ]
            self.folds[j] = (nets, np.array(card["cuts"]["real"]))
        return self.folds[j]

    def load_bpe(self):
        if self.generator is None:
            area = self.root / "bpe16"
            seal = verified_json(area / "fit.json", FIT)
            p = self.root / "r15/text/norm.npz"
            if (
                seal["release"]
                or seal["seeds"] != list(TEXT_SEEDS)
                or digest(p) != seal["normalization"]
                or any(digest(area / k) != h for k, h in seal["files"].items())
            ):
                raise ValueError("generator changed")
            with np.load(p, allow_pickle=False) as state:
                norm = dict(state)
            tok = sp.SentencePieceProcessor(
                model_proto=(area / "bpe.model").read_bytes()
            )
            if tok.vocab_size() != 513 or tok.unk_id() != 0:
                raise ValueError("tokenizer drift")
            nets = []
            for s in TEXT_SEEDS:
                model = Generator(len(norm["center"]), 512)
                model.load_state_dict(load_file(area / f"{s}.safetensors"))
                nets.append(model.eval())
            self.generator = (norm, tok, nets)
        return self.generator

    @torch.inference_mode()
    def pieces(self, x):
        norm, _tok, nets = self.load_bpe()
        v = normalize(extract(x, ("v15",))[0]["v15"], norm)[None, :, :]
        n = torch.tensor([v.shape[1]])
        enc = [net.encode(v, n) for net in nets]
        count = torch.stack([e[1] for e in enc]).mean(0).round().long().clamp(1, 128)
        logits = torch.stack(
            [net.decode(a[0], n, count) for net, a in zip(nets, enc, strict=True)]
        ).mean(0)
        if not torch.isfinite(logits).all():
            raise ValueError("decoder failure")
        return (logits.argmax(1) + 1).tolist()

    def margins(self, x, folds):
        g = geometry(x)
        z = []
        for j in folds:
            nets, cut = self.fold(j)
            z.append(np.mean([infer(net, [g])[0, :2] for net in nets], 0) - cut)
        return np.mean(z, 0)

    def process(self, x, row, dev, probe):
        result = quality(x)
        if not probe or result["status"] == "abstencion":
            return result
        margins = self.margins(x, range(5) if dev else [row["fold"]])
        result.update(
            status="experimental",
            samples=len(x),
            generator_pieces=len(self.pieces(x)),
            operators={
                a: {"margin": float(m), "marked": bool(m > 0)}
                for a, m in zip(AXES, margins, strict=True)
            },
        )
        return result

    def run(self, pose=None, video=None, probe=False):
        if (pose is None) == (video is None):
            raise ValueError("choose one track")
        field, value = (
            ("key", pose.stem) if pose is not None else ("video", digest(video))
        )
        selection = lookup(self.root, field, value)
        if selection is None:
            return abstain("fuera_de_la_lista_revisada")
        tag, row = selection
        if pose is not None:
            x = load_pose(pose, row["key"], row["pose"])
        else:
            s, _ = screened(video)
            if not s["ok"] or s["n"] != row["frames"] or s["video"] != value:
                return abstain("toma_individual_no_confirmada")
            from .camera import capture, pack, sequence

            (sample,) = capture(video, seconds=None)
            x = pack(sequence(sample, None), None).astype("f2")[:, :505]
            if digest(video) != value:
                raise ValueError("video changed")
        if len(x) != row["samples"]:
            return abstain("reloj_inconsistente")
        return self.process(x, row, tag == "dev", probe)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--pose", type=Path)
    g.add_argument("--video", type=Path)
    p.add_argument(
        "--probe",
        action="store_true",
        help="Return experimental margins only on approved footage",
    )
    a = p.parse_args()
    print(
        json.dumps(
            Probe(a.root).run(a.pose, a.video, a.probe),
            allow_nan=False,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
