"""Compare historical targets and two sequence encoders on exactly the same Spanish text.
Usage: python sequence_fidelity.py annotations.csv tokenizer.py text.model frozen_probe.py
Prints aggregates only. No geometry, weights, test/dev samples, or model predictions are used.
"""
import argparse
import ast
import collections
import csv
import functools
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import statistics
import sys
import unicodedata

from replay import select
from t116_target_audit import eligible_superset, factor_set, tokens

EOS = 256


def byte_target(text):
    """257 possible output IDs. Ids 0-255 are bytes and 256 is EOS; masks are external."""
    return (*unicodedata.normalize("NFC", text).encode("utf-8"), EOS)


def decode_byte_target(ids):
    if not ids or ids[-1] != EOS or any(type(k) is not int or not 0 <= k < EOS for k in ids[:-1]):
        raise ValueError("expected UTF-8 bytes followed by exactly one EOS")
    return bytes(ids[:-1]).decode("utf-8", errors="strict")


def probes(path):
    tree = ast.parse(path.read_text())
    fn = next(q for q in tree.body if isinstance(q,ast.FunctionDef) and q.name == "external_capability")
    assign = next(q for q in fn.body if isinstance(q,ast.Assign) and any(getattr(t,"id","")=="probes" for t in q.targets))
    cases = ast.literal_eval(assign.value)
    assert len(cases)==9 and len({(example,kind) for example,kind,*_ in cases})==9
    return cases


def check_scope(rows, signatures):
    n=collections.Counter()
    diffs={label:collections.Counter() for label in signatures}
    for r in rows:
        ws = tokens(r["text"])
        original = " ".join(ws)
        baseline = {label:encode(original) for label,encode in signatures.items()}
        def check(kind, edited):
            n[kind]+=1
            text=" ".join(edited)
            for lab,enc in signatures.items():
                diffs[lab][kind]+=enc(text)!=baseline[lab]
        for i,w in enumerate(ws):
            if i+1 < len(ws) and ws[i+1]!=w:
                check("adjacent_unequal_token_swap",ws[:i]+[ws[i+1],w]+ws[i+2:])
            if w.isdecimal() and str(int(w))==w and len(str(int(w)+1))==len(w):
                check("increment_decimal_same_width",ws[:i]+[str(int(w)+1)]+ws[i+1:])
            if w=="no":
                check("delete_no",ws[:i]+ws[i+1:])
    return {k:dict(n=v,distinguished={lab:diffs[lab][k] for lab in signatures}) for k,v in n.items()}


def run(args):
    spec=importlib.util.spec_from_file_location("trusted_t52_tokenizer",args.tokenizer)
    impl=importlib.util.module_from_spec(spec);spec.loader.exec_module(impl)
    tok=impl.Tokenizer(args.model.read_bytes())
    byte=byte_target
    bpe=functools.lru_cache(maxsize=512)(lambda s: tuple(tok.encode(s)))
    sha=hashlib.sha256(args.annotations.read_bytes()).hexdigest()
    assert sha=="4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"
    with args.annotations.open(encoding="utf-8-sig",newline="") as f:
        train=[r for r in csv.DictReader(f) if r['split']=='train']
    fit,va,selection=select(train)
    upper=set(eligible_superset(fit))
    reps={"T116_superset_upper_bound":lambda s:frozenset(factor_set(tokens(s))&upper),"T52_sequence":bpe,"UTF8_NFC_EOS":byte}
    variants=probes(args.probe)
    stress=[
        ("proper_publication_La_Nacion","Habló de La Nación.","Habló de la nación."),
        ("proper_publication_La_Capital","Me recomendó La Capital.","Me recomendó la capital."),
        ("country_or_common_noun","Me acordé de la India.","Me acordé de la india."),
        ("agents_swap_equal_all_bigrams","Hoy Ana llamó a Pedro. Hoy Luis llamó a Marta. Hoy hubo reunión.","Hoy Ana llamó a Marta. Hoy Luis llamó a Pedro. Hoy hubo reunión."),
        ("polarity_scope_equal_all_bigrams","Hoy Ana dijo que no venía. Hoy Luis dijo que sí venía. Hoy hubo reunión.","Hoy Ana dijo que sí venía. Hoy Luis dijo que no venía. Hoy hubo reunión."),
        ("quantity_attribution_equal_all_bigrams","Hoy Ana contó doce votos. Hoy Luis contó tres votos. Hoy hubo reunión.","Hoy Ana contó tres votos. Hoy Luis contó doce votos. Hoy hubo reunión.")]
    for k,a,b in stress:
        if k.endswith('all_bigrams'):
            def counts(x):
                ws=tokens(x)
                return collections.Counter(ws),collections.Counter(zip(ws,ws[1:]))
            assert counts(a)==counts(b)
    def changed(a,b):return {lab:enc(a)!=enc(b) for lab,enc in reps.items()}
    test_probes=[dict(example=ex,contrast=k,distinct=changed(a,b)) for ex,k,a,b in variants]
    stress_probe=[dict(contrast=k,distinct=changed(a,b)) for k,a,b in stress]
    lengths=collections.defaultdict(list)
    totals=collections.Counter()
    normalized_collision=collections.defaultdict(set)
    for row in train:
        ref=unicodedata.normalize('NFC',row['text'])
        ts=bpe(ref)
        tb=byte(ref)
        observed=tok.decode(ts)
        norm=" ".join(ref.casefold().split())
        stripped=" ".join(ref.split())
        totals['T52_exact_surface']+=observed==ref
        totals['T52_exact_own_normalization']+=observed==norm
        totals['T52_lowercase_effect_only']+=observed!=ref and ref.casefold()==observed
        totals['UTF8_exact_surface']+=decode_byte_target(tb)==ref
        normalized_collision[ts].add(ref)
        # Compare both including exactly one EOS. T52 native encode() omits it.
        lengths["T52_with_EOS"].append(len(ts)+1)
        lengths["UTF8_with_EOS"].append(len(tb))
    assert totals['UTF8_exact_surface']==len(train)
    for s in ("","Ñandú","¿Nació en 2013?","N\u0303","👋🏽"):
        assert decode_byte_target(byte(s))==unicodedata.normalize('NFC',s)
    for bad in ([256,256],[1,2],[255,256],[-1,256],[]):
        try:decode_byte_target(bad)
        except (ValueError,UnicodeError):pass
        else:raise AssertionError("invalid bytes or EOS accepted")
    data={}
    for label,n in lengths.items():
        vals=sorted(n);data[label]=dict(min=min(n),median=statistics.median(n),p95=vals[(len(vals)*95+99)//100-1],max=max(n),sum=sum(n))
    out=dict(source_annotations_sha256=sha,T116_selection_sha256=selection,
        historical_tokenizer_sha256=hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
        T52_model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        external_probe_sha256=hashlib.sha256(json.dumps(variants,ensure_ascii=False,separators=(",",":")).encode()).hexdigest(),
        scopes={"550_train_metadata_selected":check_scope(fit,reps),"96_historical_holdout_metadata_selected":check_scope(va,reps)},
        round_trip_official_train=dict(n=len(train),**totals,T52_token_sequences_shared_by_distinct_NFC_references=sum(len(v)>1 for v in normalized_collision.values())),
        target_lengths_official_train_including_EOS=data,external_spanish_contrasts=test_probes,
        authored_case_and_attribution_controls=stress_probe,
        interpretation="T116 figures bound what its real 84 factors may distinguish. T52 uses the checkpoint-specific historical encoder. UTF8 predicts 256 byte IDs plus EOS. Greater representability is no evidence of visual translation. Official test and dev excluded.")
    print(json.dumps(out,indent=2,ensure_ascii=False))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("annotations","tokenizer","model","probe"):
        parser.add_argument(arg,type=Path)
    run(parser.parse_args())
