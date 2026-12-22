"""Post-seal V24 scoring. Never assign truth to perturbed video."""

from statistics import mean

from .transfer import digest
from .v11_surface import surface
from .v15_text_score import read
from .v21_data import save
from .v21_select import f1
from .v23_score import iou
from .v23_text import tokens
from .v24 import MODES, NATIVE, PROTOCOL, TASK, decoder, inputs
from .v24_motion import KINDS, WORDS

REF = "5c27639017164507d3433827893537483976133bbbaeb910ffb38b255b116d23"
A = "e1a3ebfd98b9bfb38cac4fb0d169bb5a34d64427ec6f8c3d849291abb36ee055"
B = "25308ecee05c2467aa0008e5018e34855b94921b5d8ec48f99ee154ac275bd93"
PAIR = ((509, 356), (16504, 16502))
TARGET = {i: j for pair in PAIR for j, i in enumerate(pair)}
ROUTES = ("archive", "native")


def margin(r, j):
    return r["scores"][j] - r["scores"][1 - j]


def measure(views, j, anchor, kind):
    a, b = [views[v][kind] for v in ROUTES]
    overlap = iou(a["span"], b["span"])
    readings = {}
    for k, d in zip(ROUTES, [a, b], strict=True):
        center = sum(d["span"]) // 2
        u = margin(d, j)
        drops = {
            tag: u - margin(d[tag], j)
            for tag in [
                "removed",
                "matched",
                "removed_inner",
                "matched_inner",
                "removed_face",
                "matched_face",
            ]
        }
        readings[k] = {
            "correct": d["word"] == WORDS[j],
            "center": center,
            "inside": anchor[0] <= center < anchor[1],
            "margin": u,
            "drops": drops,
            "stronger": drops["removed"] > max(0, drops["matched"]),
            "inner": drops["removed_inner"] > max(0, drops["matched_inner"]),
            "tempo": all(d[tag]["word"] == WORDS[j] for tag in ("early", "late")),
        }
    ok = overlap >= 0.5 and all(
        v["correct"] and v["inside"] and v["stronger"] for v in readings.values()
    )
    return {
        "by_view": readings,
        "iou": overlap,
        "tentative_window": anchor,
        "passes": ok,
        "robust": ok and all(v["inner"] and v["tempo"] for v in readings.values()),
    }


def lexical(r, j):
    return int(r["word"] == WORDS[j])


def accuracy(d, labels, route):
    out = {}
    for name in (*KINDS, "duration", "masks", "posture", "edges"):
        z = [d[i][route][name] for i in labels]
        if name in KINDS:
            out[name] = {
                "correct": sum(
                    lexical(r, j) for r, j in zip(z, labels.values(), strict=True)
                ),
                "emitted": sum(bool(r["word"]) for r in z),
                "forced": sum(
                    r["choice"] == j for r, j in zip(z, labels.values(), strict=True)
                ),
            }
        else:
            out[name] = {
                "forced": sum(r == j for r, j in zip(z, labels.values(), strict=True))
            }
    return out


def language(keys, route, mode, refs, spanish):
    y = [refs[i] for i in keys]
    z = [spanish[str(i)][route][mode] for i in keys]
    s = surface(y, z, False)
    return {
        **{
            k: s[k]
            for k in ["n", "words", "edits", "wer", "abstentions", "exact_clips"]
        },
        "f1": mean(f1(a, b) for a, b in zip(y, z, strict=True)),
    }


def verify(root, out):
    rows, spans, train, test, _, _ = inputs(root)
    dec = decoder(root, out, rows, test)
    h = digest(out / "transfer.json")
    transfer = read(out / "transfer.json", h)
    seal = read(out / "seal.json", transfer["reader"])
    f = read(out / "fit.json", seal["fit"])
    if (
        f["train"] != train
        or f["held"] != test
        or f["weights"] != digest(out / "weights.safetensors")
        or f["task"] != TASK
        or f["native"] != NATIVE
        or f["contract"] != PROTOCOL
        or transfer["model"] != digest(out / "spanish/fit.json")
    ):
        raise ValueError("invalid receipt")
    seen = {
        int(k): {"archive": r}
        for k, r in read(out / "training.json", seal["seen"]).items()
    }
    blind = {int(k): v for k, v in read(out / "blind.json", seal["blind"]).items()}
    spanish = read(out / "spanish.json", transfer["hypotheses"])
    if (
        sorted(blind) != test
        or sorted(seen) != train
        or sorted(map(int, spanish)) != test
    ):
        raise ValueError("missing observations")
    return rows, spans, seen, blind, spanish, dec.vocab, h


def assess(root, out):
    _rows, spans, seen, d, g, vocab, h = verify(root, out)
    refs = {int(k): v for k, v in read(root / "lab24/refs.json", REF).items()}
    anchors = {
        int(k): v["window"]
        for k, v in read(root / "contrast24/anchors.json", A).items()
    }
    anchors.update(
        {
            10000 + int(k): v
            for k, v in read(root / "inventory24/anchors.json", B).items()
        }
    )
    train = {i: WORDS.index(next(iter(v))) for i, v in spans.items()}
    targets = accuracy(seen, train, "archive")
    pos = {i for i in d if set(tokens(refs[i])) & {"4", "6", *WORDS}}
    if pos != set(TARGET) | {514}:
        raise ValueError("review background")
    controls = sorted(set(d) - pos)
    if len(controls) != 64:
        raise ValueError("wrong control cohort")
    counts = {route: accuracy(d, TARGET, route) for route in ROUTES}
    local = {}
    false = {}
    checks = {}
    for k in KINDS:
        false[k] = {
            i: d[i]["archive"][k]["word"]
            for i in controls
            if d[i]["archive"][k]["word"]
        }
    for k in ("M", "C"):
        info = {i: measure(d[i], j, anchors[i], k) for i, j in TARGET.items()}
        local[k] = {
            "items": info,
            "contrast": [all(info[i]["passes"] for i in pair) for pair in PAIR],
            "robust": [all(info[i]["robust"] for i in pair) for pair in PAIR],
        }
        checks[k] = {
            r: {
                mode: {
                    "correct": sum(
                        lexical(d[i][r][k][mode], j) for i, j in TARGET.items()
                    ),
                    "emitted": sum(bool(d[i][r][k][mode]["word"]) for i in TARGET),
                }
                for mode in MODES
            }
            for r in ROUTES
        }
    view = {}
    for i in [509, 356, 118, 16504, 16502, 16506]:
        view[i] = {"ref": refs[i], "anchor": anchors[i]}
        for r in ROUTES:
            m = d[i][r]["M"]
            view[i][r] = {
                **{key: m[key] for key in ["span", "control", "word", "scores"]},
                "removed": m["removed"]["scores"],
                "matched": m["matched"]["scores"],
                "spanish": g[str(i)][r]["real"],
            }
    item = {}
    for i, j in TARGET.items():
        cases = {}
        for r in ROUTES:
            w = g[str(i)][r]["real"]
            t = tokens(w)
            cases[r] = {
                "exact": t == tokens(refs[i]),
                "has_value": bool(set(t) & {WORDS[j], str(4 + 2 * j)}),
                "wrong_value": bool(set(t) & {WORDS[1 - j], str(6 - 2 * j)}),
            }
        item[i] = {"missing": sorted(set(tokens(refs[i])) - set(vocab)), "cases": cases}
    text = {
        r: {
            mode: language(TARGET, r, mode, refs, g)
            for mode in ("real", "removed", "matched", "shuffle")
        }
        for r in ROUTES
    }
    text["all_archive"] = language(sorted(d), "archive", "real", refs, g)
    complete = [
        all(item[i]["cases"][r]["exact"] for i in pair for r in ROUTES) for pair in PAIR
    ]
    status = {
        "release": False,
        "human_validation": False,
        "full_translation": all(complete),
        "independent_confirmation": False,
        "same_object": False,
        "local_pairs": sum(local["M"]["contrast"]),
        "false_alarms": len(false["M"]),
        "learnt_order": False,
        "next": "seek_fixed_referent_and_control_false_alarms",
    }
    z = {
        "trained_positive": targets,
        "primary": counts,
        "local": local,
        "controls": checks,
        "false_alarms": false,
        "negative_n": len(controls),
        "spanish": text,
        "spanish_details": item,
        "complete_pairs": complete,
        "decision": status,
        "transfer": h,
        "refs": REF,
        "anchors": [A, B],
        "viewer": save(out / "view.json", view),
    }
    print(save(out / "report.json", z))
    print(status)
