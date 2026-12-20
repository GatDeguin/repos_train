"""Inference-only port for the frozen SHuBERT encoder. Local cached input windows."""

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

import torch
from torch.nn import functional as F

from .visual import DINO

HASH = {
    **DINO,
    "temporal": "9087f47602401c07c44a9c70164ca1387373938ac4642149126a43e61c20cd7d",
}
IDS = {
    "hands": "1V9m8pPglhpyvK2CHrE9Q7KaKF_VZicc9",
    "face": "1uDHlD7uyJu5KDYWJE9TQxEiwJdfl71sw",
    "temporal": "1x7FxQcLev33kfR5NVZjH0cLCbQ1XOo_X",
}


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, i in IDS.items():
        dest = folder / (name + ".pt")
        if dest.exists():
            if digest(dest) != HASH[name]:
                raise ValueError("Existing checkpoint mismatch")
            continue
        tmp = dest.with_suffix(".part")
        url = (
            "https://drive.usercontent.google.com/download?id="
            + i
            + "&export=download&confirm=t"
        )
        with urllib.request.urlopen(url, timeout=120) as res, open(tmp, "wb") as f:
            shutil.copyfileobj(res, f, length=2**20)
        if digest(tmp) != HASH[name]:
            raise ValueError("Unexpected checkpoint")
        tmp.replace(dest)


class Temporal:
    def __init__(self, folder, device="cpu"):
        p = Path(folder) / "temporal.pt"
        if digest(p) != HASH["temporal"]:
            raise ValueError("unrecognized temporal checkpoint")
        d = torch.load(p, mmap=True, map_location="cpu", weights_only=True)
        self.w = {
            k: v.to(device) for k, v in d["model"].items() if not k.startswith("heads.")
        }
        self.device = device
        v = self.w["encoder.pos_conv.0.weight_v"]
        self.conv = v * (
            self.w["encoder.pos_conv.0.weight_g"] / v.norm(dim=(0, 1), keepdim=True)
        )

    @torch.inference_mode()
    def __call__(self, rgb, body):
        w = self.w

        def lin(x, k):
            return F.linear(x, w[k + ".weight"], w[k + ".bias"])

        def norm(x, k):
            return F.layer_norm(x, (x.size(-1),), w[k + ".weight"], w[k + ".bias"])

        rgb = torch.as_tensor(rgb, dtype=torch.float32, device=self.device)
        pose = torch.as_tensor(body, dtype=torch.float32, device=self.device)
        rgb = rgb.repeat_interleave(4, dim=0)[: len(pose)]
        if len(rgb) != len(pose):
            raise ValueError("alignment")
        vectors = [
            lin(norm(t, "layer_norm_" + a), b + "_proj")
            for t, a, b in (
                (rgb[:, 2], "face", "face"),
                (rgb[:, 0], "lhand", "left_hand"),
                (rgb[:, 1], "rhand", "right_hand"),
                (pose, "body", "body_posture"),
            )
        ]
        x = lin(torch.cat(vectors, dim=-1), "post_extract_proj").unsqueeze(0)
        y = F.conv1d(
            x.transpose(1, 2),
            self.conv,
            w["encoder.pos_conv.0.bias"],
            padding=16,
            groups=16,
        )
        x = norm(x + F.gelu(y[:, :, :-1].transpose(1, 2)), "encoder.layer_norm")
        n = x.size(1)
        if n % 2:
            x = F.pad(x, (0, 0, 0, 1))
        mask = torch.arange(x.size(1), device=x.device) < n
        outputs = []
        for i in range(12):
            k = f"encoder.layers.{i}."
            qkv = [
                lin(x, k + "self_attn." + p + "_proj")
                .reshape(1, -1, 12, 64)
                .transpose(1, 2)
                for p in "qkv"
            ]
            a = F.scaled_dot_product_attention(
                *qkv, attn_mask=mask[None, None, None, :]
            )
            x = norm(
                x
                + lin(a.transpose(1, 2).reshape(1, -1, 768), k + "self_attn.out_proj"),
                k + "self_attn_layer_norm",
            )
            x = norm(
                x + lin(F.gelu(lin(x, k + "fc1")), k + "fc2"), k + "final_layer_norm"
            )
            if i in (5, 8, 11):
                outputs.append(F.layer_norm(x[0, :n], (768,)))
        return torch.stack(outputs).mean(0).cpu().numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    download(p.parse_args().folder)
