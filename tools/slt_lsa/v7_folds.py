"""Withdraw matched pairs with prior text or evidence of a rebroadcast."""

from .train import tokens


def grams(words):
    return {words[i : i + 8] for i in range(len(words) - 7)}


def keep(rows, training):
    if not training or any(r["split"] != "train" for r in training) or len(rows) % 2:
        raise ValueError("expected training references and aligned pairs")
    prior = {tuple(tokens(r["text"])) for r in training}
    phrases = {g for t in prior for g in grams(t)}

    def novel(r):
        w = tuple(tokens(r["text"]))
        repeat = (
            r["video_ref"].endswith("04042021")
            and 259 <= int(r["id"].rsplit("_", 1)[-1]) <= 369
        )
        return not (repeat or w in prior or grams(w) & phrases)

    return [
        i
        for j in range(0, len(rows), 2)
        if novel(rows[j]) and novel(rows[j + 1])
        for i in (j, j + 1)
    ]
