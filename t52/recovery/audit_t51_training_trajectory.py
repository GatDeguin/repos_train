"""Summarize the existing T51 optimization trajectory; no new model or split."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
source = ROOT / "t51/recovery/artifact/frozen.json"
models = json.loads(source.read_text())["models"]
rows = {}
for name, model in models.items():
    history = model["history"]
    cal = [float(row["cal_token_nll"]) for row in history]
    fit = [float(row["fit_online_token_nll"]) for row in history]
    assert len(cal) == 12
    rows[name] = {
        "epochs": len(cal), "selected_epoch": model["selected_epoch"],
        "cal_nll_first": cal[0], "cal_nll_last": cal[-1], "cal_nll_best": min(cal),
        "cal_nll_epoch9": cal[8], "last3_epoch_cal_nll_change": cal[-1]-cal[8],
        "cal_steps_with_improvement": sum(b < a for a, b in zip(cal, cal[1:])),
        "fit_online_nll_first": fit[0], "fit_online_nll_last": fit[-1],
        "teacher_forced_perplexity_first": math.exp(cal[0]),
        "teacher_forced_perplexity_best": math.exp(min(cal)),
    }
out = {
    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    "stage": "T51 existing training trajectory only", "models": rows,
    "not_a_new_experiment": True, "not_a_semantic_improvement": True,
    "limitations": [
        "Online FIT NLL mixes parameter states during each epoch; not an exact selected-model FIT versus CAL gap.",
        "Teacher-forced token perplexity does not measure free generation fidelity.",
        "CAL is historical and selected checkpoints; these trends do not select T52 hyperparameters or certify convergence.",
    ],
    "next_diagnostic_question": "Does longer predeclared optimization improve frozen-source generalization, or only FIT memorization?",
}
output = Path(__file__).with_name("t51_training_trajectory.json")
output.write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps({"output": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "models": len(rows)}))
