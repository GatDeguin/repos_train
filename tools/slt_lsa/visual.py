"""Local RGB and geometry. No filenames, texts, audio or episode fields in model inputs."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .corpus import sha

DINO = {
    "hands": "c6ffaf9fbf57b906a5f288b8dbbbeb8651a5cf7a37623fa284cb8e56bf640d85",
    "face": "ebf07e5720a2ccbee559a89f2a8afd7b85ba14bf9ff156842cefb3de5be59bcb",
}
FACE = [
    1,
    4,
    6,
    10,
    13,
    14,
    17,
    33,
    46,
    52,
    55,
    61,
    65,
    70,
    78,
    81,
    93,
    105,
    107,
    133,
    145,
    152,
    159,
    172,
    234,
    263,
    276,
    282,
    285,
    291,
    295,
    300,
    308,
    311,
    323,
    334,
    336,
    362,
    374,
    386,
    397,
    454,
]
BODY = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 20, 23, 24]
SIZE = 56
RATE = 16


class Vision:
    """Frozen SHuBERT DINOv2 ViT-S/14 teachers with registers, interpolated positions."""

    def __init__(self, folder, device="cpu"):
        self.weights = {}
        self.device = device
        for name, h in DINO.items():
            path = Path(folder) / (name + ".pt")
            if sha(path.read_bytes()) != h:
                raise ValueError(f"{name} weights changed")
            d = torch.load(path, weights_only=True, map_location="cpu")["teacher"]
            self.weights[name] = {
                k[9:]: v.to(device) for k, v in d.items() if k.startswith("backbone.")
            }

    @torch.inference_mode()
    def embed(self, images, name):
        if not len(images):
            return np.empty((0, 384), np.float32)
        w = self.weights[name]
        x = torch.as_tensor(np.stack(images), device=self.device).float() / 255.0
        x = (
            (x - x.new_tensor([0.485, 0.456, 0.406]))
            / x.new_tensor([0.229, 0.224, 0.225])
        ).permute(0, 3, 1, 2)

        def lin(x, k):
            return F.linear(x, w[k + ".weight"], w[k + ".bias"])

        def norm(x, k):
            return F.layer_norm(x, (384,), w[k + ".weight"], w[k + ".bias"], 1e-6)

        x = F.conv2d(
            x, w["patch_embed.proj.weight"], w["patch_embed.proj.bias"], stride=14
        )
        n, c, h, b = x.shape
        pos = w["pos_embed"]
        patches = pos[:, 1:].transpose(1, 2).reshape(1, 384, 16, 16)
        pe = F.interpolate(patches, size=(h, b), mode="bicubic", align_corners=False)
        x = torch.cat(
            [
                (w["cls_token"] + pos[:, :1]).expand(n, -1, -1),
                w["register_tokens"].expand(n, -1, -1),
                (x + pe).flatten(2).transpose(1, 2),
            ],
            1,
        )
        for i in range(12):
            k = f"blocks.{i}."
            qkv = (
                lin(norm(x, k + "norm1"), k + "attn.qkv")
                .reshape(n, -1, 3, 6, 64)
                .permute(2, 0, 3, 1, 4)
            )
            y = (
                F.scaled_dot_product_attention(*qkv.unbind(0))
                .transpose(1, 2)
                .reshape(n, -1, 384)
            )
            x = x + lin(y, k + "attn.proj") * w[k + "ls1.gamma"]
            x = (
                x
                + lin(F.gelu(lin(norm(x, k + "norm2"), k + "mlp.fc1")), k + "mlp.fc2")
                * w[k + "ls2.gamma"]
            )
        return norm(x[:, 0], "norm").cpu().numpy()


def indices(n, fps):
    if not np.isfinite(fps) or not 1 <= fps <= 240 or n < 1:
        raise ValueError("clock")
    return np.unique(
        np.floor(np.arange(0, (n - 1) * RATE / fps + 1e-9) * fps / RATE).astype(int)
    ).clip(0, n - 1)


def geometry(d, ix):
    xy = d["xy"][ix]
    m = d["mask"][ix]
    face = d["face_xy"][ix]
    fm = d["face_mask"][ix]
    metric = d["source_dimensions"] / d["source_dimensions"][1]
    a = xy * metric
    dist = np.linalg.norm(a[:, 11] - a[:, 12], axis=-1)
    ok = m[:, 11] & m[:, 12] & (dist > 0.025)
    center = (a[:, 11] + a[:, 12]) / 2
    scale = np.maximum(dist, 0.025)[:, None, None]
    coords = [(a[:, BODY] - center[:, None]) / scale]
    masks = [m[:, BODY] & ok[:, None]]
    for j in [33, 54]:
        hand = a[:, j : j + 21]
        valid = m[:, j : j + 21] & m[:, j : j + 1] & ok[:, None]
        shape = (hand - hand[:, :1]) / scale * 3
        shape[:, 0] = (hand[:, 0] - center) / scale[:, 0]
        coords.append(shape)
        masks.append(valid)
    f = face[:, FACE] * metric
    fd = np.linalg.norm(f[:, 7] - f[:, 25], axis=-1)
    coords.append((f - f[:, :1]) / np.maximum(fd, 0.02)[:, None, None])
    masks.append(
        fm[:, FACE] & fm[:, 1:2] & (fd > 0.02)[:, None] & fm[:, 33:34] & fm[:, 263:264]
    )
    mask = np.concatenate(masks, axis=1)
    x = np.where(mask[..., None], np.concatenate(coords, axis=1).clip(-3, 3), 0)
    delta = np.zeros_like(x)
    delta[1:] = np.where((mask[1:] & mask[:-1])[..., None], x[1:] - x[:-1], 0)
    # SHuBERT seven-point pose in normalized signing space.
    u = np.maximum(np.linalg.norm(xy[:, 11] - xy[:, 12], axis=-1) / 2, 0.005)
    origin = np.stack((xy[:, 0, 0] - 3 * u, xy[:, 2, 1] - 0.5 * u), 1)
    body = (xy[:, [0, 11, 12, 13, 14, 15, 16]] - origin[:, None]) / (
        u[:, None, None] * np.array([6.0, 7.0])
    )
    body = np.where(ok[:, None, None], body, 0).clip(-2, 2).reshape(len(ix), 14)
    return dict(
        pos=x.astype("f"),
        motion=delta.astype("f"),
        mask=mask,
        body=body.astype("f"),
        times=(ix / d["fps"]).astype("f"),
    )


def crop(frame, xy, valid, factor):
    h, w = frame.shape[:2]
    if valid.sum() < 5:
        return None
    pts = xy[valid] * [w, h]
    lo = pts.min(0)
    hi = pts.max(0)
    size = int(np.ceil((hi - lo).max() * factor))
    if size < 10 or size > max(w, h) * 1.1:
        return None
    x, y = np.rint((lo + hi - size) / 2).astype(int)
    # Samples outside the camera are black. Only local hand/face regions are read.
    s = size / SIZE
    return cv2.warpAffine(
        frame,
        np.float32([[s, 0, x], [0, s, y]]),
        (SIZE, SIZE),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
    )[:, :, ::-1].copy()


def patches(frame, d, i):
    return [
        crop(frame, d["xy"][i, j : j + 21], d["mask"][i, j : j + 21], 1.4)
        for j in (33, 54)
    ] + [crop(frame, d["face_xy"][i], d["face_mask"][i], 1.14)]


def encode_chunks(vision, frames):
    out = np.zeros((len(frames), 3, 384), "f")
    for name, parts in [("hands", (0, 1)), ("face", (2,))]:
        pairs = [
            (t, p) for t, row in enumerate(frames) for p in parts if row[p] is not None
        ]
        for k in range(0, len(pairs), 96):
            batch = pairs[k : k + 96]
            out[tuple(zip(*batch))] = vision.embed(
                [frames[t][p] for t, p in batch], name
            )
    return out


def extract(d, vision=None, video=None):
    ix = indices(len(d["xy"]), d["fps"])
    data = geometry(d, ix)
    rgb = np.zeros(((len(ix) + 3) // 4, 3, 384), "f")
    if video is not None:
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            if (
                not cap.isOpened()
                or abs(cap.get(cv2.CAP_PROP_FPS) - d["fps"]) > 0.08
                or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != len(d["xy"])
            ):
                raise ValueError("Incompatible video and pose clocks")
            queue = []
            last = -1
            for i in ix[::4]:
                for _ in range(i - last):
                    if not cap.grab():
                        raise EOFError("Missing frame")
                good, frame = cap.retrieve()
                if not good:
                    raise EOFError("Frame decoding failed")
                queue.append(patches(frame, d, i))
                last = i
            rgb = encode_chunks(vision, queue)
        finally:
            cap.release()
    data["rgb"] = rgb.astype("float16")
    if not all(np.isfinite(arr).all() for arr in data.values()):
        raise ValueError("nonfinite embedding")
    return data
