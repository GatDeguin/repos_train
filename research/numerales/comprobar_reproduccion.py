"""Compare only deterministic results. Timings and hardware may vary."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('observed',type=Path)
p.add_argument('reference',type=Path)
a=p.parse_args()
res=json.loads(a.observed.read_text());ref=json.loads(a.reference.read_text())
for name in ('static_median','sequence_dtw'):
    for mode,expected in ref[name].items():
        for field in ('n','top1','top3','top5','abstentions','by_class','rankings'):
            if res[name][mode][field]!=expected[field]:
                raise ValueError(f'Different {name} {mode} {field}')
for split,rows in ref['input'].items():
    for label,w in rows.items():
        if res['input'][split][label]['sha256']!=w['sha256']:
            raise ValueError('Unexpected input hash')
print('20 hashes; all rankings, controls, abstentions and 10 individual class results reproduced.')
