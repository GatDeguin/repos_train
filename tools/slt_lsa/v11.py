"""Research inference for V11. Only a list of events or a pose enters inference."""

from pathlib import Path

import torch

from .transfer import digest
from .v6_score import load
from .v10 import transform
from .v11_realizer import ARMS, SEEDS, batches, collate, load_model, observation
from .v11_roles import intervene
from .v11_vision import MODES as DIRECT
from .v11_vision import Vision


def sentence(events, order, marks):
    result = []
    n = len(events)
    if sorted(order[:n]) != list(range(n)):
        raise ValueError("incomplete permutation")
    for idx, (opening, closing) in zip(order[:n], marks[:n], strict=True):
        result.append(
            ("¿" if opening else "") + events[idx][0] + ("?" if closing else "")
        )
    return " ".join(result)


def stable_pointer(values, used):
    """Break numerical ties in canonical order, including unknown embeddings.
    Completely consumed rows, ignored by sentence(), have a dummy index zero.
    """
    allowed = values.masked_fill(used, -torch.inf)
    ties = allowed >= (allowed.amax(1, keepdim=True) - 1e-9)
    return ties.to(torch.int8).argmax(1)


@torch.inference_mode()
def decode(nets, matrix):
    """At each step average scores before selection and remove one occurrence."""
    b, t, _ = matrix.shape
    rows = torch.arange(b)
    used = matrix[:, :, 0] == 0
    enc = [net.encode(matrix) for net in nets]
    last = [net.start.expand(b, 1, -1) for net in nets]
    hidden = [q[1] for q in enc]
    word_order = []
    marks = []
    for step in range(t):
        states = []
        scores = []
        for i, net in enumerate(nets):
            _, _, keys, adj = enc[i]
            y, hidden[i] = net.order(last[i], hidden[i])
            states.append(y)
            logits = (net.q(y) @ keys.transpose(1, 2)).squeeze(1) / keys.size(-1) ** 0.5
            if step:
                logits += adj[rows, word_order[-1]]
            scores.append(logits)
        values = torch.stack(scores).mean(0)
        if not torch.isfinite(values).all():
            raise ValueError("nonfinite pointer")
        ix = stable_pointer(values, used)
        word_order.append(ix)
        used[rows, ix] = True
        flags = []
        for i, net in enumerate(nets):
            last[i] = enc[i][0][rows, ix][:, None, :]
            flags.append(net.sign(torch.cat((states[i], last[i]), 2)).squeeze(1))
        marks.append(torch.stack(flags).mean(0) > 0)
    return torch.stack(word_order, 1).tolist(), torch.stack(marks, 1).tolist()


class Realizers:
    def __init__(self, root):
        self.nets = {}
        self.cards = {}
        first = None
        for arm in ARMS:
            self.nets[arm] = {}
            for s in SEEDS:
                name = f"{arm}-{s}"
                dest = Path(root) / name
                cfg, net = load_model(dest)
                if cfg["seed"] != s or cfg["arm"] != arm:
                    raise ValueError("incorrect run")
                if first is None:
                    first = cfg
                    self.vocab = {w: i for i, w in enumerate(cfg["vocab"])}
                    self.train, self.held = cfg["train"], cfg["held"]
                if any(
                    cfg[k] != first[k] for k in ("vocab", "train", "held", "epochs")
                ):
                    raise ValueError("incomparable realizers")
                self.cards[name] = digest(dest / "model.json")
                # Double precision keeps scores stable across batch shapes.
                self.nets[arm][s] = net.double()

    def generate(self, events, mode="real", seed=None):
        if not events:
            return []
        arm = "bag" if mode == "bag" else "real"
        nets = self.nets[arm]
        active = list(nets.values()) if seed is None else [nets[seed]]
        records = [intervene(row, mode) for row in events]
        samples = [(observation(row, self.vocab), None) for row in records]
        outputs = [None] * len(samples)
        for group in batches(samples):
            m, _ = collate([samples[i] for i in group])
            order, marks = decode(active, m)
            for i, seq, flags in zip(group, order, marks, strict=True):
                outputs[i] = sentence(records[i], seq, flags)
        return outputs


class Translator:
    """Copy-and-order events from one clip. Never receives reference words."""

    def __init__(self, root, device="cpu"):
        root = Path(root)
        card = load(root / "model.json")
        if (
            str(device) != "cpu"
            or card["version"] != 11
            or card["release"]
            or card["freeze"] != digest(root / "frozen.json")
        ):
            raise ValueError("unsupported V11 model")
        record = load(root / "frozen.json")
        self.language = Realizers(root)
        self.visual = Vision(root / "vision")
        if record["checkpoints"] != self.language.cards or record["vision"] != digest(
            root / "vision/model.json"
        ):
            raise ValueError("different V11 components")

    def events(self, xs, mode="real"):
        if mode in DIRECT:
            return self.visual.predict(xs, mode)
        return self.visual.predict([transform(x, mode) for x in xs])

    def infer(self, x):
        text = self.language.generate(self.events([x]))[0]
        return {"text": text, "terminated": True}
