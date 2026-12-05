"""Diagnostic of an annotated plural in TRAIN windows. No fitting or test use."""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
RECORDING = 'noticias-en-lengua-de-senas-argentina-resumen-semanal-28032021'
MODES = ['original','static','reverse','shuffle','blank','mask_only','wrong_video']

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser()
    for name in ['project','annotations','metadata','weights','out']:
        p.add_argument(name,type=Path)
    args = p.parse_args()
    sys.path[:0] = [str(args.project/'research'), str(args.project/'tools')]
    import t116_causal_relational as t
    n = t.n
    brief = json.loads((BASE/'cn_rows.json').read_text())
    keyed = {f"{RECORDING}_{d['suffix']}":d for d in brief}
    assert digest(args.annotations) == '4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb'
    with args.annotations.open() as f:
        rows = {r['id']:r for r in csv.DictReader(f) if r['split']=='train' and r['id'] in keyed}
    with args.metadata.open() as f:
        meta = {r['id']:r for r in csv.DictReader(f) if r['id'] in rows}
    assert set(keyed)==set(rows)==set(meta)
    start=time.monotonic()
    def get(i):
        row=rows[i].copy()
        row['pose_url']=t.b.cat.url_t(row['pose_file'],'pose')
        val=n.acquire(row)
        if val[0] is None: val=n.acquire(row)
        return val
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        bank=dict(zip(keyed, ex.map(get,keyed)))
    with np.load(args.weights,allow_pickle=False) as cp:
        v=[tuple(f) for f in json.loads(cp['vocab_json'].item())]
        proj=(cp['scale'], cp['projection'])
        params=tuple(cp[k] for k in ('P','C','B'))
    transform=time.monotonic()
    samples=[]
    cropped={}
    for i, q in keyed.items():
        data=bank[i]
        hit=t.prev.targets([{'text':q['pl']},{'text':q['sg']}],v)
        diff=hit[0]-hit[1]
        bare_pl=q['pl'].removeprefix('las ')
        bare_sg=q['sg'].removeprefix('una ').removeprefix('la ')
        bare=t.prev.targets([{'text':bare_pl},{'text':bare_sg}],v)
        diff_bare=bare[0]-bare[1]
        m=meta[i]
        r=rows[i]
        info={'example':q['example'],'clip':i,'source_seconds':[q['start'],q['end']],
              'changed_factors':int(np.count_nonzero(diff)),'plural_factors':int(hit[0].sum()),
              'singular_factors':int(hit[1].sum()),'dataset_detected_people':int(m['signers_amount']),
               'inferred_signer':m['infered_signer'],'delta_text':diff,'bare_text':diff_bare,
              'changed_with_determiners_removed':int(np.count_nonzero(diff_bare)),
              'differential_factors':[[str(v[j][1]),int(diff[j])] for j in np.flatnonzero(diff)]}
        if data[0] is None:
            info['admission']='read_error:'+str(data[4])
        else:
            fps=data[-1]
            # Publisher uses at most 0.5s padding on both ends and the available gap if shorter.
            pre=min(.5,float(m['prev_delta'] or .5))
            post=min(.5,float(m['post_delta'] or .5))
            t0=float(m['start'])-pre
            duration=float(m['end'])+post-t0
            residual=abs(len(data[0])/fps-duration)
            a=int(np.ceil((q['start']-t0)*fps))
            b=int(np.ceil((q['end']-t0)*fps))
            info.update(pose_sha256=data[2],pose_bytes=data[3],read_frames=len(data[0]),fps=fps,
                        window_frames=[a,b],duration_residual_seconds=residual)
            if residual > .15 or not 0<=a<b<=len(data[0]):
                info['admission']='unresolved_alignment'
            else:
                cut=(data[0][a:b],data[1][a:b],*data[2:])
                hand=cut[1][:,7:49].any(1)
                info['observed_hand_frame_fraction']=float(hand.mean())
                info['admission']='valid_pose' if t.old.valid(n.fixed(cut)) else 'insufficient_observation'
                if info['admission']=='valid_pose': cropped[i]=cut
        samples.append(info)
    for k,s in enumerate(samples):
        i=s['clip']
        d=s.pop('delta_text')
        bare=s.pop('bare_text')
        if i not in cropped: continue
        s['controls']={}
        s['bare_controls']={}
        s['alignment_sensitivity']={}
        base=bank[i]
        first,last=s['window_frames']
        shift=round(.25*base[5])
        windows={'left_250ms':(first-shift,last-shift),'right_250ms':(first+shift,last+shift),
                 'expand_250ms':(first-shift,last+shift),'trim_250ms':(first+shift,last-shift),
                 'whole_catalog_clip':(0,len(base[0]))}
        P,C,B=params
        for key,(a,b) in windows.items():
            a=max(a,0); b=min(b,len(base[0]))
            if b<=a: continue
            z=n.encode_local(n.local(base[0][a:b],base[1][a:b],base[5]),proj)
            candidate=n.forward(*n.pad([z]),P,C)[0][0]+B
            s['alignment_sensitivity'][key]={'frames':[a,b],'margin':float(candidate@d),'bare_margin':float(candidate@bare)}

        ids=list(cropped)
        for mode in MODES:
            src=ids[(ids.index(i)+1)%len(ids)] if mode=='wrong_video' else i
            x,mask,fps=n.transformed(cropped[src],mode,i)
            seq=n.encode_local(n.local(x,mask,fps),proj)
            P,C,B=params
            o=n.forward(*n.pad([seq]),P,C)[0][0]+B
            s['controls'][mode]=float(o@d)
            s['bare_controls'][mode]=float(o@bare)
    report={'dataset_revision':'2d50746aac2d6640a5d955e26264424b93401a28','paper_doi':'10.5281/zenodo.7956672',
        'input_checksums':{k:digest(path) for k,path in {'protocol':BASE/'protocol.json','rows':BASE/'cn_rows.json','weights':args.weights,'annotations':args.annotations,'source_metadata':args.metadata}.items()},
        'wrong_source':'next admitted window in fixed article order; same original recording',
        'score':'raw T116 replica logits dotted with (plural target - singular target); every reference is plural',
        'samples':samples,'aggregate':{},'lexical_test_opened':False,
        'download_and_setup_seconds':transform-start, 'inference_and_subsequence_preparation_seconds':time.monotonic()-transform,
        'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    for mode in MODES:
        obs=[s['controls'][mode] for s in samples if mode in s.get('controls',{})]
        report['aggregate'][mode]={'n':len(obs),'plural':sum(x>1e-8 for x in obs),'ties':sum(abs(x)<=1e-8 for x in obs),'singular':sum(x< -1e-8 for x in obs)}
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(report['aggregate']);print([(s['clip'],s['admission']) for s in samples])
if __name__=='__main__': main()
