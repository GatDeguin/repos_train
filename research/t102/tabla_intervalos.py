"""Create a timing-only index from accepted and rejected caption cues."""
import argparse
import csv
import json
from pathlib import Path

def export(private_cues, output):
    rows=json.loads(private_cues.read_text())
    keys=['source_id','recording_group','cue_id','start_s','end_s','sample_count','distinct_tokens_in_common','jaccard_asr','accepted_weak_es']
    with output.open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(keys)
        for i,row in enumerate(rows,1):
            writer.writerow([154655,'educar_juanito_development',i,row['start'],row['end'],row['grid_samples'],
                             row['asr_shared_types'],format(row['asr_jaccard'],'.8f'),int(row['asr_supported'])])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('private_cues',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    export(args.private_cues,args.output)
