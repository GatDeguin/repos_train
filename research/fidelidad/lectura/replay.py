"""Replay only metadata selectors from unmodified pinned source functions. Never load official DEV or TEST text into a sample."""
import argparse
import ast
import collections
import csv
import functools
import hashlib
import json
import os
from pathlib import Path
import re
import types
import unicodedata
import numpy as np
from t116_target_audit import audit_probes, audit_targets, eligible_superset

SOURCE = Path(os.environ.get("T116_SOURCE", Path(__file__).resolve().parent / "source"))

def module(prefix, names, **refs):
    file = next(SOURCE.glob(f"t{prefix}_*.py"))
    tree = ast.parse(file.read_text())
    wanted = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert set(n.name for n in wanted) == set(names)
    m = types.ModuleType(file.stem)
    m.__dict__.update(np=np, collections=collections, hashlib=hashlib, re=re, unicodedata=unicodedata, SEED=prefix, **refs)
    exec(compile(ast.Module(body=wanted,type_ignores=[]),str(file),"exec"), m.__dict__)
    return m

def select(train):
    b = module(105, ["H","textvec","duration","pair_rows"],D=256)
    b.H = functools.lru_cache(None)(b.H)
    b.textvec = functools.lru_cache(None)(b.textvec)
    rank = module(111,["disjoint","match"],b=b)
    prev112 = module(112,["terms","select"],b=b,rank=rank)
    prev113 = module(113,["select","vocab","targets"],b=b,rank=rank,prev=prev112)
    prior114 = module(114,["select"],b=b,rank=rank,prev=prev113)
    p = module(115,["select"],b=b,rank=rank,prev=prev113,prior=prior114)
    t = module(116,["select"],b=b,rank=rank,prev=prev113,p=p)
    fit, _, dv, _ = t.select(train)
    val = [r for _,pairs in dv for pair in pairs for r in pair]
    selection = b.H("\n".join(r["id"] for r in fit+val))
    assert selection == "fd33aafe260331681900949607cf13729a11576d2c595a8239ad980f3dfd6b7f"
    return fit, val, selection

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("annotations",type=Path)
    args = parser.parse_args()
    h = hashlib.sha256(args.annotations.read_bytes()).hexdigest()
    assert h == "4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"
    with args.annotations.open(encoding="utf-8-sig",newline="") as f:
        train = [r for r in csv.DictReader(f) if r["split"] == "train"]
    fit, val, sel = select(train)
    upper = eligible_superset(fit)
    print(json.dumps({
        "catalog_sha256":h,"t116_selection_sha256":sel,"actual_t116_train_admitted":472,
        "official_train_row_count":len(train),"selected_fit":len(fit),"selected_inner":len(val),
        "selected_train_groups":len({r['video_ref'] for r in fit}),
        "scope":"Superset of exact vocabulary; identical encodings here imply identical historical T116 targets. Differing encodings are inconclusive for T116. No pose admission or visual inference.",
        "superset_train":audit_targets(fit,upper),"superset_historical_reserved_before_admission":audit_targets(val,upper),
        "authored_contrasts_distinguished_by_superset":audit_probes(upper)
    },ensure_ascii=False,indent=2))
if __name__ == "__main__": main()
