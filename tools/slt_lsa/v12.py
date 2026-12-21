"""V12-A visual events only. No subtitles, clip identifiers or reference inputs."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

from .transfer import digest
from .v6_score import load
from .v11_vision import SIZE, matrix
from .v12_joint import DIRECT, Decoder, infer
from .v12_train import CAPTURE, check_predictions, contract

TRAINING = "2c780ed9295bd8324668d45ad0aa0ede2994fb82e2ee3c4411536944c25dca01"


def _validate(model, dimensions, count, shuffled):
    shapes = {
        "mean": (dimensions,),
        "scale": (dimensions,),
        "prior": (count,),
        "weight": (dimensions, count),
    }
    if shuffled:
        shapes["perm"] = shapes["weight"]
    if set(model) != set(shapes) or any(
        model[k].shape != shape
        or model[k].dtype.kind != "f"
        or not np.isfinite(model[k]).all()
        for k, shape in shapes.items()
    ):
        raise ValueError("invalid V12 tensor")
    if (model["scale"] <= 0).any() or (model["prior"] < 0).any():
        raise ValueError("invalid V12 scale or prior")


class Predictor:
    """Load a frozen V12-A transfer directory without access to evaluation data."""

    def __init__(self, root):
        root = Path(root)
        card = load(root / "model.json")
        weights = root / "ridge.safetensors"
        inventory = root / "table.json"
        if (
            card.get("version") != 12
            or card.get("release") is not False
            or card.get("protocol") != contract("main")
            or card.get("training") != TRAINING
            or card.get("capture") != CAPTURE
            or card.get("table") != digest(inventory)
            or card.get("weights") != digest(weights)
        ):
            raise ValueError("incompatible V12-A checkpoint")
        self.table = load(inventory)
        state = load_file(str(weights))
        prefix = "availability_"
        self.base = {k: v for k, v in state.items() if not k.startswith(prefix)}
        self.avail = {
            k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)
        }
        n = len(self.table["lex"]) + 1 + len(self.table["pairs"])
        _validate(self.base, SIZE["real"], n, True)
        _validate(self.avail, SIZE["availability"], n, False)
        if not np.array_equal(self.base["prior"], self.avail["prior"]):
            raise ValueError("inconsistent V12 priors")
        Decoder(self.table, self.base["prior"])

    def predict(self, xs):
        """Return (modes, budget) for independent clips with a packed 505-column prefix.

        All six conditions share the primary visual word budget. This raw diagnostic
        returns events even on missing observations for matched null-input tests.
        """
        xs = list(xs)
        if not xs:
            return {k: [] for k in DIRECT}, np.empty(0, dtype=np.int32)
        z = matrix(xs)
        modes, budget = infer(
            self.table, self.base, self.avail, z["real"], z["availability"]
        )
        check_predictions(modes, budget)
        return modes, budget

    def infer(self, x):
        """Return one unordered list of hypotheses, never a translated sentence."""
        modes, _ = self.predict([x])
        return {"events": modes["real"][0], "release": False, "text": None}


def diagnostic(model, d):
    """Apply the existing camera coverage screen before exposing experimental events."""
    from .camera import pack

    t = np.asarray(d["times"])
    if (
        t.ndim != 1
        or not len(t)
        or len(t) != len(d["mask"])
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
    ):
        raise ValueError("invalid camera clock")
    hands = float(d["mask"][:, 17:59].mean())
    gap = float(np.quantile(np.diff(t), 0.9)) if len(t) > 1 else None
    good = len(t) >= 12 and hands >= 0.125 and gap is not None and gap < 0.2
    result = (
        model.infer(pack(d, None).astype(np.float16))
        if good
        else {"events": [], "text": None, "release": False}
    )
    result.update(
        status="experimental" if good else "abstencion",
        samples=len(t),
        start=float(t[0]),
        end=float(t[-1]),
        hands=hands,
        gap_p90=gap,
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, help="Directorio transfer de V12-A")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path)
    src.add_argument("--camera", type=int)
    p.add_argument(
        "--experimental",
        action="store_true",
        required=True,
        help="Eventos de investigación, sin subtítulos",
    )
    p.add_argument("--whole", action="store_true", help="Procesar el archivo completo")
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--hop", type=float, default=2)
    a = p.parse_args()
    if a.camera is not None and (a.whole or a.camera < 0):
        p.error("La cámara requiere índice no negativo y ventanas finitas")
    if not (
        0 < a.hop <= a.seconds
        and math.isfinite(a.seconds)
        and round(a.seconds * 16) > 0
    ):
        p.error("Ventana o paso inválido")
    from .camera import capture, sequence

    model = Predictor(a.model)
    src = a.video if a.video is not None else a.camera
    emitted = False
    for window in capture(src, None if a.whole else a.seconds, a.hop):
        result = diagnostic(model, sequence(window, None))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
        emitted = True
    if not emitted:
        p.error("No se recibieron cuadros")


if __name__ == "__main__":
    main()
