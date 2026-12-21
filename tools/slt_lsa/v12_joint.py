"""V12: predict unordered lexical edges and compare decoders at fixed length."""

from collections import Counter, defaultdict

import numpy as np

from .v11_vision import labels, permutation

ROLES = frozenset(("neg", "question", "subject", "object", "indirect"))
SEEDS = (1201, 1202, 1203)
DIRECT = ("real", "v11", "independent", "prior", "availability", "permuted")
PERTURB = ("blank", "static", "shuffle", "reverse", "no_hands", "no_face")


def edges(seq):
    return Counter((w, r, h) for w, r, h in seq if r in ROLES and h)


def targets(events, episodes):
    lex, y = labels(events, episodes)
    tags = {(w, r) for w, r, i, _ in lex if i == 1}
    forms = {w for w, _ in tags}
    support = defaultdict(set)
    for row, g in zip(events, episodes, strict=True):
        for e in edges(row):
            support[e].add(g)
    pairs = [
        list(e)
        for e, s in sorted(support.items())
        if len(s) >= 2 and e[0] != e[2] and e[:2] in tags and e[2] in forms
    ]
    ix = {tuple(e): i for i, e in enumerate(pairs)}
    q = np.zeros((len(events), len(ix)), dtype=np.float64)
    for i, row in enumerate(events):
        for e in edges(row):
            if e in ix:
                q[i, ix[e]] = 1.0
    return {"lex": lex, "pairs": pairs}, np.column_stack((y, q))


def ridge(x, y, episodes=None):
    """Standardize at fit time only. Optional paired fit on shuffled labels."""
    if len(x) != len(y) or not len(y) or not np.isfinite(x).all():
        raise ValueError("bad training data")
    mu = x.mean(0)
    scale = x.std(0).clip(min=1e-4)
    u = (x - mu) / scale
    prior = y.mean(0)
    a = y - prior
    g = u.T @ u
    g.flat[:: len(g) + 1] += 0.1 * len(x)
    rhs = u.T @ a
    if episodes is not None:
        if len(episodes) != len(y):
            raise ValueError("missing episode")
        rhs = np.column_stack((rhs, u.T @ a[permutation(episodes)]))
    w = np.linalg.solve(g, rhs)
    state = {"mean": mu, "scale": scale, "prior": prior, "weight": w[:, : len(prior)]}
    if episodes is not None:
        state["perm"] = w[:, len(prior) :]
    return {k: np.ascontiguousarray(v) for k, v in state.items()}


def response(model, x, perm=False):
    v = (x - model["mean"]) / model["scale"]
    return v @ model["perm" if perm else "weight"] + model["prior"]


def lengths(z, n):
    return np.rint(np.expm1(np.clip(z[:, n], np.log(2), np.log(33)))).astype(np.int32)


class Decoder:
    """No sentence, episode, clip identity or partner is used for decoding."""

    def __init__(self, table, prior):
        lex = table["lex"]
        self.lex = lex
        self.n = len(lex)
        self.pairs = table["pairs"]
        if self.n < 1 or len(prior) != self.n + 1 + len(self.pairs):
            raise ValueError("incompatible labels")
        self.prior = prior
        self.denom = 0.5 + np.sqrt(prior)
        first = {(w, r): j for j, (w, r, i, _) in enumerate(lex) if i == 1}
        by_word = defaultdict(list)
        for (w, _), j in first.items():
            by_word[w].append(j)
        self.left = np.array([first[w, r] for w, r, _ in self.pairs], dtype=np.int64)
        self.heads = [by_word[h] for _, _, h in self.pairs]
        if not all(self.heads):
            raise ValueError("missing governor")

    def choose(self, z, budget, mode="real", support=None):
        """Use a single length from the V11 visual path for all counterfactuals."""
        if z.shape != (len(budget), len(self.prior)) or not np.isfinite(z).all():
            raise ValueError("bad scores")
        if np.any((budget < 1) | (budget > min(self.n, 32))):
            raise ValueError("bad decoded length")
        scores = np.round((z - 0.5 * self.prior) / self.denom, 10)
        tokens = scores[:, : self.n]
        if mode == "v11" or not self.pairs:
            order = np.empty((len(z), 0), dtype=int)
        else:
            # First occurrence of the most likely role for each nucleus.
            right = np.column_stack(
                [np.asarray(ids)[tokens[:, ids].argmax(1)] for ids in self.heads]
            )
            joint = 0.25 * (
                tokens[:, self.left] + np.take_along_axis(tokens, right, axis=1)
            )
            if mode != "independent":
                joint += scores[:, self.n + 1 :]
            if support is not None:
                if support.shape != joint.shape:
                    raise ValueError("wrong support")
                # Sort by emission count, then by the score of V12-A.
                order = np.lexsort((-joint, -support), axis=1)[:, :1]
                joint = support - 1
            else:
                order = np.argsort(-joint, kind="stable", axis=1)
        result = []
        for k, n in enumerate(budget):
            chosen = {}
            linked = set()
            for e in order[k]:
                if (
                    joint[k, e] <= 0
                    or len(chosen) + 2 > n
                    or len(chosen) >= 2 * min(4, max(1, n // 4))
                ):
                    break
                w, _, h = self.pairs[e]
                if w in linked or h in linked:
                    continue
                chosen[self.left[e]] = h
                chosen[right[k, e]] = None
                linked.update((w, h))
            for j in np.argsort(-tokens[k], kind="stable"):
                if len(chosen) == n:
                    break
                chosen.setdefault(j, None)
            counts = Counter(self.lex[j][0] for j in chosen)
            seq = []
            for j, fixed in chosen.items():
                w, r, _, options = self.lex[j]
                h = (
                    fixed
                    if fixed is not None
                    else next(
                        (v for v in options if not v or counts[v] > int(w == v)), ""
                    )
                )
                seq.append([w, r, h])
            if len(seq) != n:
                raise ValueError("incomplete prediction")
            result.append(sorted(seq))
        return result


def infer(table, base, avail, x, c):
    raw = response(base, x)
    budget = lengths(raw, len(table["lex"]))
    d = Decoder(table, base["prior"])
    predictions = {
        "real": d.choose(raw, budget),
        "v11": d.choose(raw, budget, "v11"),
        "independent": d.choose(raw, budget, "independent"),
        "prior": d.choose(np.broadcast_to(d.prior, raw.shape), budget),
        "availability": d.choose(response(avail, c), budget),
        "permuted": d.choose(response(base, x, True), budget),
    }
    return predictions, budget
