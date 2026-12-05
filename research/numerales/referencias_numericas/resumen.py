"""Convert private event logs to aggregate counts and timing statistics."""
import argparse
import json
from pathlib import Path
import statistics
import hashlib

def numeric(path):
    run=json.loads(path.read_text())
    metrics={}
    for mode,row in run['summary'].items():
        fields=['n','top1','top3','top5','macro_f1','accepted','abstentions','conditional_accuracy','strict_one_correct_distinct','models_ms','frames']
        metrics[mode]={f:row[f] for f in fields}
    delays=[r['events'][0]['time'] for r in run['rows']['clean'] if r['events']]
    return {'conditions':metrics,'extraction_seconds_including_per_file_startup':sum(r['seconds'] for r in run['extract']),
            'median_first_event_s_among_emissions':statistics.median(delays) if delays else None,
            'node_max_rss_kib':run['peak_rss_kib'],'node':run['node'],'sha256_motor':run['motor_sha'],'sha256_weights':run['weights_sha']}

def aggregate(fit,val,ood):
    neg=json.loads(ood.read_text())
    return {'scope':'Numbers 1–10, isolated. Default stock model search space 0–10. Negative clips carry one different labeled lexical concept. One clip per class in the positive development set. Signer identities unknown.',
            'fit_integration':numeric(fit),'development':numeric(val),'lexical_negatives':{'n_frames':sum(r['n_frames'] for r in neg['rows']),
            'extraction_seconds_including_per_file_startup':sum(r['extract_seconds'] for r in neg['rows']),
            'conditions':neg['summaries'],'confidence_range_of_false_emissions':[min(e['confidence'] for r in neg['rows'] for e in r['events']),max(e['confidence'] for r in neg['rows'] for e in r['events'])] if any(r['events'] for r in neg['rows']) else None,
            'stratum_label_note':'The OOD scorer retained its prespecified stratum name historical_gloves_unverified; full SHA-256 comparison later verified all ten development clips in that stratum are from LSA64 CUT.'}}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for f in ('fit','val','ood','output'): p.add_argument(f,type=Path)
    o=p.parse_args()
    o.output.write_text(json.dumps(aggregate(o.fit,o.val,o.ood),indent=2)+'\n')
