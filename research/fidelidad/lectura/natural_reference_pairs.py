"""Find naturally occurring text minimal pairs in official TRAIN without using TEST/DEV.
Reports only aggregate text metadata and private-interval multiplicities, never subtitles.
"""
import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from replay import select
from t116_target_audit import tokens, factor_set, eligible_superset

def candidates(rows):
    keys = defaultdict(list)
    numbers = set("uno una un dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve veinte treinta cuarenta cincuenta sesenta setenta ochenta noventa cien mil".split())
    # Restrict written lexical numbers to unambiguous numeral forms. Un/una/uno can be articles and pronouns.
    numbers.difference_update(("uno","un","una"))
    for row in rows:
        ws = tuple(tokens(row["text"]))
        if len(ws) < 3:
            continue
        for i, word in enumerate(ws):
            if word.isdecimal() or word in numbers:
                kind = "decimal" if word.isdecimal() else "number_word"
                key = (kind, ws[:i]+("_NUM_",)+ws[i+1:])
                keys[key].append((row, word))
            elif word == "no":
                keys[("no_presence",ws[:i]+ws[i+1:])].append((row,1))
    for row in rows:
        words = tuple(tokens(row["text"]))
        key = ("no_presence",words)
        if key in keys and len(words) >= 2:
            keys[key].append((row,0))
    return keys

def summarize(rows, upper, fit):
    keys = candidates(rows)
    dedup = {}
    for (kind,_), items in keys.items():
        for (a,x),(b,y) in itertools.combinations(items,2):
            if x == y or a['id']==b['id']:
                continue
            key = kind,tuple(sorted([a['id'],b['id']]))
            dedup[key] = a,b
    counts = defaultdict(Counter)
    matched_ids = defaultdict(set)
    matched_groups = defaultdict(set)
    for (kind,_),(a,b) in dedup.items():
        same = a['video_ref'] == b['video_ref']
        ls = [("all_recordings",True),("same_recording_nonoverlap", same and (float(a['end'])<=float(b['start']) or float(b['end'])<=float(a['start']))),("both_recordings_outside_T116_fit", a['video_ref'] not in fit and b['video_ref'] not in fit)]
        encoded = lambda q: set(upper)&factor_set(tokens(q['text']))
        for section, cond in ls:
            if cond:
                sk = section + "/" + kind
                counts[sk]['pairs']+=1
                counts[sk]['identical_target_even_with_superset']+=int(encoded(a)==encoded(b))
                matched_ids[sk].update((a['id'],b['id']))
                matched_groups[sk].update((a['video_ref'],b['video_ref']))
    return {sk: dict(counts[sk], clips=len(matched_ids[sk]),recordings=len(matched_groups[sk])) for sk in sorted(counts)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("annotations",type=Path)
    ann=p.parse_args().annotations
    assert hashlib.sha256(ann.read_bytes()).hexdigest()=="4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb"
    with ann.open(encoding="utf-8-sig",newline="") as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='train']
    fit,_,sha=select(rows)
    print(json.dumps({"metadata_only":True,"official_train":len(rows),"selection_sha256":sha,"pairs":summarize(rows,eligible_superset(fit),{q['video_ref'] for q in fit}),"meaning":"Two original catalog Spanish references with identical normalized context except one numeral or insertion/removal of no. Linguistic truth of corresponding signs unverified; zero entries omitted, category can be empty. Multiplicities are pairs, not independent observations."},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
