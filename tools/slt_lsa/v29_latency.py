"""Post-hoc truncations of the real pose trajectories. No online latency claim."""

from pathlib import Path

from .v21_data import save
from .v29_data import TEST, data, held_frames, resample
from .v29_discriminative import decide, restore_e
from .v29_model import agree
from .v29_stress import FIT_E


def evaluate(root):
    model = restore_e(root, FIT_E)
    frames = held_frames(root)
    outputs = {}
    for k, p in data(root, TEST).items():
        a, b = frames[k]
        outputs[k] = {}
        for offset in range(49):
            obs = [decide(*model, x) for x in resample(p, a, b + offset)]
            outputs[k][str(offset)] = agree(obs)
    return save(root / "r29/latency.json", outputs)


if __name__ == "__main__":
    print(evaluate(Path(".")))
