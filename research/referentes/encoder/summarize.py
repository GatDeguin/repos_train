"""Small public aggregator preserving every control, per-concept scores and input hashes."""
import argparse,collections,json
from pathlib import Path
p=argparse.ArgumentParser()
for k in ('raw','metadata','baseline','out'):p.add_argument(k,type=Path)
a=p.parse_args()
j=json.loads(a.raw.read_text());rows=json.loads(a.metadata.read_text())
labels={r['id']:r['label'] for r in rows}
by_id={r['id']:r for r in rows}
sel=j['selected_scores']['original']
res={'selected_encoder_weight_and_center':j['selected'],'fit_n':j['fit_n'],'fit_pairs_with_hand':j['fit_pairs_with_hand'],'fit_cv':j['cv_candidates'],'peak_rss_kib':j['rss_kib'],'raw_inputs':j['raw']}
def small(v):return {k:q for k,q in v.items() if k!='by_class'}
res['controls']={mode:small(v) for mode,v in j['selected_scores'].items()}
res['contact_only']={mode:small(v) for mode,v in j['contact_only_scores'].items()}
res['duration_mask']=small(j['time_mask_only']);res['wrong_clip']=small(j['wrong_clip'])
res['by_concept']={labels[k]:{m:w['by_class'][k]['rank'] for m,w in j['selected_scores'].items()} for k in sel['by_class']}
if set(sel['by_class']) & set(by_id) and next(iter(sel['by_class'])).startswith('sign_'):
    previous=json.loads(a.baseline.read_text())
    comparisons={}
    for key in ('full_sequence_dtw','learned_distance'):
        pair=collections.defaultdict(lambda:collections.Counter())
        for k,v in sel['by_class'].items():
            now=v['rank']==1;before=bool(previous[key]['real']['by_class'][labels[k]]['top1'])
            name='both' if now and before else 'new_only' if now else 'old_only' if before else 'neither'
            pair['all'][name]+=1
            pair[by_id[k]['presentation']][name]+=1
        comparisons[key]=dict(pair)
    res['paired_against_previous']=comparisons
a.out.write_text(json.dumps(res,indent=2,ensure_ascii=False)+'\n')
