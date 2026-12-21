"""Reproduce the bounded V10 experiment or close it after independent recount.

Each cycle consumes a specific set of previously registered cohorts. A failed
screen changes the next research question, never the weights after evaluation.
"""

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

from .transfer import digest
from .v6_score import load
from .v9_data import save
from .v10_predict import PANELS, verify_decisions
from .v10_recount import run as recount
from .v10_score import verdict


def crosscheck(summary, other):
    if set(summary) != set(PANELS) or set(other["panels"]) != set(PANELS):
        raise ValueError("incomplete recount")
    checks = 0

    def compare(a, b):
        nonlocal checks
        if not (
            (a is None and b is None)
            or (
                a is not None
                and b is not None
                and math.isclose(a, b, abs_tol=1e-9, rel_tol=0)
            )
        ):
            raise ValueError(f"recount mismatch {a!r}, {b!r}")
        checks += 1

    for p, panel in other["panels"].items():
        here = summary[p]["conditions"]
        if set(panel["modes"]) != {
            k for k, v in here.items() if "rank" in v and not k.isdigit()
        }:
            raise ValueError("inconsistent conditions")
        for name, data in panel["modes"].items():
            d = data["all"]
            for k in ("n", "content", "wer", "terminated", "exact_clips"):
                compare(d[k], here[name][k])
            if p != "novel":
                compare(d["exact_pairs"], here[name]["exact_pairs"])
                for k, label in (
                    ("lex", "words"),
                    ("neg", "negative"),
                    ("q", "question"),
                ):
                    stat = here[name]["rank"][label]
                    compare(d["rank"][k]["accuracy"], stat["score"])
                    compare(d["rank"][k]["pairs"], stat["n"])
                    compare(d["rank"][k]["decisions"], stat["labels"])
    return checks


def next_step(decision, summary, diagnostic):
    order = all(decision["criteria"][p + "_order"] for p in ("test", "fresh_dev"))
    agreement = all(
        summary[p]["conditions"]["real"]["rank"]["specific"]["tolerant"] is not None
        and summary[p]["conditions"]["real"]["rank"]["specific"]["tolerant"] > 0.5
        for p in ("test", "fresh_dev")
    )
    composition = all(
        diagnostic[p]["reference_all"]["semantic"]["successes"] > 0
        for p in ("test", "unseen")
    )
    if not (decision["lexical_transfer"] and agreement):
        first = "visual_transfer"
        action = "Comparar alineación local con etiquetas correctas y etiquetas permutadas dentro de la misma emisión de TRAIN. Medir especificidad con validación cruzada por emisión y reservar un grupo sin tocar."
    elif not order:
        first = "temporal_order"
        action = "Contrastar ventanas en orden y permutadas antes del codificador. Repetir en emisiones disjuntas con igual disponibilidad."
    elif not composition:
        first = "semantic_representation"
        action = "Probar roles y alcance de los operadores con entradas de referencia de TRAIN, antes de modificar de nuevo el detector."
    elif not decision["semantic_screen"]:
        first = "free_translation"
        action = "Comparar decodificación condicionada por intervalos contra la base a igual cobertura, con énfasis en núcleo negado y tema de pregunta."
    else:
        first = "replication"
        action = "Exigir una grabación nueva con contraste observable y réplica automática antes de revisar el hito."
    return {
        "first_unresolved": first,
        "next_experiment": action,
        "specific_above_half": agreement,
        "beats_reordering": order,
        "reference_assisted_semantic_hits_on_both": composition,
        "human_validation": False,
        "publish_subtitles": False,
        "refit_on_exposed_test": False,
    }


def close(a):
    root = a.out

    def archive(name, item):
        if a.check and not (root / name).is_file():
            raise ValueError("expected a completed result")
        save(root / name, item)

    selection = load(root / "selected.json")
    verify_decisions(root, selection)
    summary = load(root / "summary.json")
    ref = load(a.run9 / "summary.json")
    decision = verdict(summary, ref)
    if decision != load(root / "verdict.json") or decision["release"]:
        raise ValueError("invalid decision")
    other = recount(a.csv, a.run9, root)
    checks = crosscheck(summary, other)
    archive("recount.json", other)
    statuses = next_step(decision, summary, load(root / "diagnostic/summary.json"))
    # Changing the set of exposures or a checkpoint invalidates the prior receipt.
    keep = {
        k: digest(root / k)
        for k in (
            "concepts.json",
            "selected.json",
            "frozen.json",
            "seals.json",
            "summary.json",
            "verdict.json",
            "diagnostic/summary.json",
            "recount.json",
            "repair/selection.json",
            "reserve_audit.json",
            "localization.json",
            "localization_summary.json",
        )
    }
    model_files = {
        f.relative_to(root).as_posix(): digest(f)
        for ext in ("*.safetensors", "*.npz")
        for f in sorted(root.rglob(ext))
    }
    record = {
        "protocol": selection["protocol"],
        "parent": "7171605550e9bcacefe39c3968b93ad3f6e770e1",
        "prior_results": digest(a.run9 / "summary.json"),
        "catalog": digest(a.csv),
        "artifacts": keep,
        "weights": model_files,
        "selected": selection["selected"]["name"],
        "levels": [
            {
                "budget": c["level"],
                "retained": c["retained"],
                "incumbent": c["incumbent"],
            }
            for c in selection["events"]
        ],
        "exposures": {
            k: {
                "keys": h,
                "use": "selection"
                if k == "dev"
                else "historical after this assessment",
            }
            for k, h in PANELS.items()
        },
        "recount_checks": checks,
        "clips": other["clips_checked"],
        "series": other["series_checked"],
        "decision": decision,
        "continuation": statuses,
    }
    archive("cycle.json", record)
    print("crosschecked", checks, statuses, flush=True)


def execute(a):
    # A replication starts from prepared V9 inputs, all verified pose blocks,
    # and an offline metadata snapshot. Never overwrite a closed experiment.
    c, b, h, d, t, o = a.csv, a.v8, a.run9, a.data, a.poses, a.out
    if o.exists() or a.pilot.exists():
        raise ValueError("choose new experiment and pilot directories")
    if not (t / "through-6744.json").is_file():
        raise ValueError("prepare all V8 pose blocks before replication")

    def call(name, *args):
        subprocess.run(
            [sys.executable, "-m", "slt_lsa.v10_" + name, *map(str, args)],
            check=True,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            },
        )

    common = (c, b, h, d, t, o)
    call("reserve", c, b, d, o, "--metadata", a.metadata, "--offline")
    call("loop", *common)
    call(
        "spanish",
        c,
        b / "prior/units5/training.json",
        o / "concepts.json",
        o / "language",
    )
    call("direct", c, b, h, d, o, t)
    call("operator", c, h, d, o / "operator")
    call("pilot", *common, a.pilot)
    repair = (c, a.pilot / "trial.json", o / "language", o / "repair")
    call("repair", *repair, "--plan")
    call("repair", *repair)
    call("predict", *common)
    call("predict", *common, "--replay")
    call("score", c, h, o)
    call("diagnose", c, h, d, o)
    call("localize", *common)


def main():
    p = argparse.ArgumentParser()
    for name in ["csv", "run9", "out"]:
        p.add_argument(name, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--run",
        action="store_true",
        help="Train on prepared inputs and assess in a new directory",
    )
    mode.add_argument("--check", action="store_true", help="Verify a closed cycle")
    for name in ("v8", "data", "poses", "metadata", "pilot"):
        p.add_argument("--" + name, type=Path)
    a = p.parse_args()
    if a.run:
        if not all((a.v8, a.data, a.poses, a.metadata, a.pilot)):
            p.error("--run requires --v8 --data --poses --metadata --pilot")
        execute(a)
    close(a)


if __name__ == "__main__":
    main()
