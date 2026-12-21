"""Extra local motion dictionary per training fold. No access to reference events."""

from pathlib import Path

import numpy as np

from .corpus import sha
from .transfer import digest
from .v6_score import load
from .v9_data import save
from .v10 import transform
from .v11_vision import matrix
from .v12_joint import PERTURB, SEEDS, Decoder, response, ridge
from .v12_local import Dictionary, windows
from .v12_train import record_model


def inputs(root, keys, ids, manifest):
    result = []
    for i in ids:
        with np.load(
            Path(root) / "train" / (keys[i] + ".npz"), allow_pickle=False
        ) as f:
            arr = f["x"]
        if manifest[i]["key"] != keys[i] or sha(arr.tobytes()) != manifest[i]["x_sha"]:
            raise ValueError("different trajectory")
        result.append(arr)
    return result


def fit_local(xt, wt, y):
    state = {}
    for s in SEEDS:
        d = Dictionary().fit(wt, s)
        x = np.column_stack((xt, d.transform(wt)))
        model = ridge(x, y)
        state.update({f"{s}_d_" + k: a for k, a in d.state().items()})
        state.update({f"{s}_r_" + k: a for k, a in model.items()})
    return state


def restore(state):
    def sub(s, p):
        prefix = f"{s}_{p}_"
        return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}

    return [(Dictionary.from_state(sub(s, "d")), sub(s, "r")) for s in SEEDS]


def decode(models, dec, x, w, budget, individual):
    all_z = [
        response(model, np.column_stack((x, d.transform(w)))) for d, model in models
    ]
    result = {"real": dec.choose(np.mean(all_z, axis=0), budget)}
    if individual:
        for s, z in zip(SEEDS, all_z, strict=True):
            result["seed" + str(s)] = dec.choose(z, budget)
    return result


def extend(a, root, keys, t, v, table, y, x, result, budget, features=None):
    if features is None:
        manifest = load(a.prior / "pose10/through-6744.json")
        wt = [windows(z) for z in inputs(a.poses, keys, t, manifest)]
        val = inputs(a.poses, keys, v, manifest)
    else:
        from .v12_features import certified, raw_path

        manifest = certified(a)
        ix = features["index"]
        wt = [features["windows"][ix[i] : ix[i + 1]] for i in t]
        val = []
        for i in v:
            with np.load(raw_path(a.poses, keys[i]), allow_pickle=False) as f:
                z = f["x"]
            if (
                manifest[i]["key"] != keys[i]
                or sha(z.tobytes()) != manifest[i]["x_sha"]
                or not np.array_equal(
                    windows(z), features["windows"][ix[i] : ix[i + 1]]
                )
            ):
                raise ValueError("local feature drift")
            val.append(z)
    if not np.array_equal(matrix(val)["real"], x[v]):
        raise ValueError("visual input drift")
    state = fit_local(x[t], wt, y)
    del wt
    weights = record_model(root, state)
    models = restore(state)
    dec = Decoder(table, models[0][1]["prior"])
    result["joint"] = result.pop("real")
    fingerprints = {}
    for mode in ("real", *PERTURB):
        arr = [transform(z, mode) for z in val]
        features = matrix(arr)["real"]
        w = [windows(z) for z in arr]
        fingerprints[mode] = sha(features.tobytes() + np.concatenate(w).tobytes())
        pred = decode(models, dec, features, w, budget, mode == "real")
        other = {k: [] for k in pred}
        for ix in np.array_split(np.arange(len(w))[::-1], 3):
            q = decode(
                models,
                dec,
                features[ix],
                [w[i] for i in ix],
                budget[ix],
                mode == "real",
            )
            for k, vals in q.items():
                other[k].extend(vals)
        if any(pred[k] != v2[::-1] for k, v2 in other.items()):
            raise ValueError("local batch drift")
        if mode == "real":
            result.update(pred)
        else:
            result[mode] = pred["real"]
    if len(set(fingerprints.values())) != len(fingerprints):
        raise ValueError("unchanged intervention")
    save(
        root / "local.json",
        {
            "weights": weights,
            "features": fingerprints,
            "seeds": list(SEEDS),
            "table": digest(root / "table.json"),
            "plan": digest(root / "plan.json"),
        },
    )
