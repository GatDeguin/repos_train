"""Measure T116 reference collisions using the exact historical terms() and targets().

python audit_reference.py [directory_with_pinned_sources]
Without a directory, the two upstream files are read from their pinned GitHub commit.
No videos or development/test rows are used.
"""
import argparse
import ast
import hashlib
import json
import re
import unicodedata
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np


REF = "a0617c58a3f057a063d4430440fa63046a800f58"
BLOBS = {
    "t112_text_structure.py": "8642b234dd91ffefce8c68805b9d4eaffa945aa8",
    "t113_factor_learning.py": "b6737217463916490ee10444ba018497c931bfaa",
}
BASE = f"https://raw.githubusercontent.com/GatDeguin/repos_train/{REF}/research/"
ARTICLE = "https://doi.org/10.34096/sys.n45.14492"
SOURCES = [
    ("15", "H4r-ssnHghU", "¿Es el diecisiete de febrero o el veinticuatro de febrero?",
     "¿Es el dieciocho de febrero o el veinticuatro de febrero?", "fecha"),
    ("16", "HhCrYakNatI", "¿Tu tarjeta está deteriorada o caducada?",
     "¿Mi tarjeta está deteriorada o caducada?", "poseedor"),
    ("17", "1MziNQhZgG8", "¿Te identificás o no te representa?",
     "¿Te identificás o te representa?", "negacion"),
]
# Constructed Spanish counterexamples; these have no LSA video or gold annotations.
BINDINGS = [
    ("cantidad_por_dia",
     "El lunes llegaron dos personas y el martes llegaron tres personas.",
     "El lunes llegaron tres personas y el martes llegaron dos personas."),
    ("destinatario_por_agente",
     "Ana le entregó la carta a Luis por la mañana y Eva le entregó la carta a Juan por la tarde.",
     "Ana le entregó la carta a Juan por la mañana y Eva le entregó la carta a Luis por la tarde."),
    ("negacion_por_dia",
     "El lunes dijo que no viajaría en tren y el martes dijo que sí viajaría en tren.",
     "El lunes dijo que sí viajaría en tren y el martes dijo que no viajaría en tren."),
]


def upstream_function(directory, path, function, namespace):
    raw = (directory / path).read_bytes() if directory else urllib.request.urlopen(BASE + path, timeout=30).read()
    digest = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if digest != BLOBS[path]:
        raise ValueError(f"Unexpected upstream content for {path}: {digest}")
    tree = ast.parse(raw)
    definition, = (n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
    module = ast.Module(body=[definition], type_ignores=[])
    exec(compile(module, path, "exec"), namespace)
    return namespace[function]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path, nargs="?")
    args = parser.parse_args()
    terms = upstream_function(args.source_dir, "t112_text_structure.py", "terms", {"re": re, "unicodedata": unicodedata})
    targets = upstream_function(args.source_dir, "t113_factor_learning.py", "targets", {"np": np, "prev": SimpleNamespace(terms=terms)})

    def evaluate(name, left, right):
        # This union is the most discriminative possible vocabulary for this pair
        # under the fixed feature map. Every learned vocabulary projects its columns.
        universe = sorted(set(terms(left)) | set(terms(right)))
        a, b = targets([{"text": left}, {"text": right}], universe)
        changed = int(np.count_nonzero(a != b))
        return {"contrast": name, "positive": left, "foil": right,
                "different_maximal_features": changed,
                "necessarily_tied_for_every_vocabulary_and_video": changed == 0}

    published = []
    for example, video, phrase, foil, kind in SOURCES:
        declaration = phrase[1:-1] + "."
        published.append({"example": example, "video": "https://youtu.be/" + video,
                          "modality": evaluate("pregunta_o_enunciado", phrase, declaration),
                          "lexical": evaluate(kind, phrase, foil)})
    bindings = [evaluate(*p) for p in BINDINGS]
    assert all(x["modality"]["necessarily_tied_for_every_vocabulary_and_video"] for x in published)
    assert all(x["lexical"]["different_maximal_features"] > 0 for x in published)
    assert all(x["necessarily_tied_for_every_vocabulary_and_video"] for x in bindings)
    print(json.dumps({"scope": "Text capability audit. Spanish paraphrases and foils by this project. No LSA/video scoring, dataset annotation, or trained weights used.",
                      "source_commit": REF, "upstream_blobs": BLOBS, "article": ARTICLE,
                      "published_examples_paraphrased": published, "constructed_compositional_cases": bindings,
                      "modality_collisions": [3, 3], "constructed_binding_collisions": [3, 3],
                      "lexical_changes_distinct_in_maximal_vocabulary": [3, 3],
                      "actual_frozen_vocabulary_lexical_coverage": None,
                      "videos_scored": 0, "signers_certified": 0,
                      "proof": "Equal vectors on the vocabulary union imply equality on every selected subset. For T116 motion the original pair margin is the dot product of the clip-logit difference with the reference-vector difference, so these collisions force an exact tie."},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
