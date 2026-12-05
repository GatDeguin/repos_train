import sys, csv, json
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from replay import select
with open(sys.argv[2],encoding='utf-8-sig') as f:
    rows=[r for r in csv.DictReader(f) if r['split']=='train']
fit,inner,sha=select(rows)
names={s['clip'] for s in json.loads(Path(sys.argv[3]).read_text())['samples']}
source=next(iter(names)).rsplit('_',1)[0]
out={}
for k,part in [('fit_before_pose_filter',fit),('historical_before_pose_filter',inner)]:
    out[k]={'matched_exact_ids':sorted(names&{r['id'] for r in part}),'clip_count_same_recording':sum(r['video_ref']==source for r in part)}
out['selection_sha256']=sha
Path(sys.argv[4]).write_text(json.dumps(out,indent=2)+'\n')
print(out)
