"""Cross-check the source pose's horizontal position at each registered reference frame."""
import argparse, concurrent.futures, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from pose_format import Pose
p=argparse.ArgumentParser()
for k in ('client','annotations','diagnostic','anchors','out'):p.add_argument(k,type=Path)
a=p.parse_args()
sys.path.insert(0,str(a.client));import train_data as c
anchors=json.loads(a.anchors.read_text())
diag=json.loads(a.diagnostic.read_text())
samples={s['clip']:s for s in diag['samples']}
with a.annotations.open() as f: rows=[r for r in csv.DictReader(f) if r['split']=='train' and r['id'] in samples]
# Human inspection of the article figures against their matched whole RGB frames.
expected={4:'derecha',5:'izquierda',10:'centro',16:'derecha'}
def one(r):
    s=samples[r['id']]; k=s['example']
    f=anchors[str(k)]['matched_frame']; raw=c.get(c.url_t(r['pose_file'],'pose'),12_000_000)
    assert hashlib.sha256(raw).hexdigest()==s['pose_sha256']
    pose=Pose.read(raw); off=0
    for co in pose.header.components:
        if 'POSE' in co.name.upper() and len(co.points)==33: break
        off+=len(co.points)
    else: raise ValueError('missing pose')
    pos=pose.body.data[f,0,off,0] /pose.header.dimensions.width
    if not np.isfinite(pos) or np.ma.is_masked(pos): raise ValueError('missing nose')
    side='izquierda' if pos<.40 else 'derecha' if pos>.60 else 'centro'
    return {'example':k,'matched_source_frame':f,'observed_signer_region':expected[k],'catalog_track_region':side,'agrees_at_still':side==expected[k]}
with concurrent.futures.ThreadPoolExecutor(4) as pool: out=sorted(pool.map(one,rows),key=lambda r:r['example'])
result={'method':'Compare independently inspected horizontal third of signer in full registered RGB frame to the tracked nose horizontal region (left below 0.4, center until 0.6, right above 0.6); one frame per window. No biometric identification.',
        'agrees':sum(r['agrees_at_still'] for r in out),'checked':len(out),'rows':out}
a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(result)
