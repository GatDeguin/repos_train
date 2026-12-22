"""Bounded decision loop for V22, with a separate post-failure diagnostic."""

from .transfer import digest
from .v15_text_score import read
from .v21_data import save
from .v22 import UNITS, VISUAL, foldrun, frozen
from .v22_align import align, export
from .v22_check import review
from .v22_data import PROTOCOL
from .v22_direction import run


def route(eligible, refit=None, direction=None):
    if not eligible:
        return "inspect_alignment"
    if refit is None:
        return "crossfit_text"
    if set(refit) != set(UNITS):
        raise ValueError("missing candidate")
    if any(refit.values()):
        return "require_replication"
    if direction is None:
        return "diagnose_direction"
    if set(direction) != {"neg", "question"}:
        raise ValueError("missing axis")
    if any(direction.values()):
        return "replicate_localization"
    return "seek_matched_examples"


def loop(root, out):
    seal = align(root, out)
    visual = read(out / "visual.json", seal)
    state = {
        "protocol": PROTOCOL,
        "visual": seal,
        "release": False,
        "full_refit": False,
        "history": [],
    }
    history = state["history"]
    history.append(route(visual["eligible"]))
    if history[-1] == "crossfit_text":
        if seal != VISUAL:
            raise ValueError("new experiment requires a separate contract")
        export(root, out, frozen(out))
        for fold in range(5):
            foldrun(root, out, fold)
        review(root, out)
        state["decision"] = digest(out / "decision.json")
        refit = read(out / "decision.json", state["decision"])["would_refit"]
        history.append(route(True, refit))
        if history[-1] == "diagnose_direction":
            review(root, out, True)
            state["direction"] = run(root, out / "direction")
            axes = read(out / "direction/summary.json", state["direction"])["axes"]
            history.append(
                route(True, refit, {k: v["localize"] for k, v in axes.items()})
            )
    state["next"] = history[-1]
    return save(out / "loop.json", state)
