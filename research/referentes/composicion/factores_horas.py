"""Do the ten candidate durations have distinct semantic targets in the frozen T116 model?"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from traduccion_horas import CONDITIONS, REFERENCES, VALUES


def run(geometry, weights, out):
    import t116_causal_relational as native
    from external_scoring import from104

    with np.load(weights, allow_pickle=False) as cp:
        vocab = [tuple(row) for row in json.loads(cp["vocab_json"].item())]
        scale = (cp["scale"],cp["projection"])
        P,C,B = cp["P"],cp["C"],cp["B"]
    target = native.prev.targets([{"text":r} for r in REFERENCES],vocab).astype(float)
    distinct = sum(not np.array_equal(a,b) for i,a in enumerate(target) for b in target[:i])
    pairs = []
    for value in VALUES:
        with np.load(geometry / f"horas_{value}.npz") as f:
            pairs.append(from104(f["xy"],f["mask"],float(1/np.median(np.diff(f["t"])))))
    result = {"sha256":hashlib.sha256(weights.read_bytes()).hexdigest(),"target_pairs":45,
              "distinguishable_pairs":distinct,"nonzero_by_phrase":[int(np.count_nonzero(v)) for v in target],
              "comparison":{}}
    for mode in CONDITIONS:
        rows = []
        for i,value in enumerate(VALUES):
            start = time.perf_counter()
            q = pairs[1-i] if mode=="wrong_source" else pairs[i]
            action = {"wrong_source":"original","zero":"mask_only"}.get(mode,mode)
            x,m,hz = native.n.transformed(q, action, f"horas_{value}")
            latent = native.n.encode_local(native.n.local(x,m,hz),scale)
            logits = native.n.forward(*native.n.pad([latent]),P,C)[0][0]+B
            scores = target @ logits
            tied = np.flatnonzero(np.isclose(scores,scores.max(),rtol=0,atol=1e-8))
            gt = scores[value-1]
            rows.append({"reference":value,"rank_best":int(np.sum(scores>gt+1e-8))+1,
                         "rank_worst":int(np.sum(scores>=gt-1e-8)), "top_tie_size":len(tied),
                         "predicted_if_unique":int(tied[0]+1) if len(tied)==1 else None,
                         "elapsed_ms":1000*(time.perf_counter()-start)})
        result["comparison"][mode] = rows
    out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    for k in ("geometry","weights","out"):
        parser.add_argument(k,type=Path)
    a = parser.parse_args()
    run(a.geometry,a.weights,a.out)
