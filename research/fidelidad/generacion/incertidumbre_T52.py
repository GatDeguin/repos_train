"""Comparaciones apareadas por grabación. Requiere filas por muestra y fuentes de acceso privado."""
import collections,io,itertools,json,sys,zipfile,csv
from pathlib import Path
import numpy as np
from evaluar_T52 import H,norm,distance
def intervals(ids, groups, bymode, modes, descriptions):
    refrows=bymode['original']
    out={}
    for mode in modes:
        row=bymode[mode];state=collections.defaultdict(lambda:[0,0,0])
        assert [r for r,_ in row]==[r for r,_ in refrows]
        for i,((ref,clean),(_,ctrl)) in enumerate(zip(refrows,row)):
            words=norm(ref).split()
            v=state[groups[i]]
            v[0]+=distance(words,norm(clean).split());v[1]+=distance(words,norm(ctrl).split());v[2]+=len(words)
        ag=np.asarray([v for _,v in sorted(state.items())]);sums=np.sum(ag,axis=0)
        pooled=float((sums[0]-sums[1])/sums[2])
        ds=ag[:,0]-ag[:,1];units=len(ag)
        permutations=sum(sum(w*t for w,t in zip(ds,z))<=sum(ds) for z in itertools.product((-1,1),repeat=units))
        loo=[float((sums[0]-sums[1]-(r[0]-r[1]))/(sums[2]-r[2])) for r in ag if sums[2]>r[2]]
        out[mode]=dict(groups=units,units=descriptions,delta_wer_pooled_pp=100*pooled,
                       delta_edits_clean_minus_control=int(sum(ds)),clean_lower_groups=int((ds<0).sum()),
                       groups_tied=int((ds==0).sum()),clean_higher_groups=int((ds>0).sum()),
                       leave_one_group_out_wer_delta_pp=[100*min(loo),100*max(loo)] if loo else None,
                       exact_one_sided_group_sign_flip_p=permutations/(2**units) if descriptions=='recordings' else None,
                       group_deltas={H(k)[:16]:dict(clean_edits=int(a),control_edits=int(b),ref_words=int(c)) for k,(a,b,c) in sorted(state.items())})
    return out
def run(p,mref,edref,hist,educ,dev,out):
    manifest=json.loads(mref.read_text());pairs=[(g['group'],a,b) for g in manifest for a,b in g['pairs']]
    with zipfile.ZipFile(p/'SLT_LSA_T73D_evidencia_20261203.zip') as z:
        rows={r['id'] for r in json.loads(z.read('fit_manifest.json'))['rows']}
        ann={r['id']:r['video_ref'] for r in csv.DictReader(io.TextIOWrapper(z.open('source_inputs/annotations.csv'),encoding='utf8')) if r['split']=='train'}
    with zipfile.ZipFile(p/'SLT_LSA_T52_CAL_pesos_evidencia_privada.zip') as z:
        seen={r['id']:r['episode'] for k in ('fit','cal') for r in json.loads(z.read(k+'_acquisition.json'))}
    hold={i for i in rows if ann[i] not in set(seen.values())};remaining=rows-seen.keys()-hold
    eg=sorted(json.loads(edref.read_text()),key=lambda u:(u['start'],u['end']))
    groups={'repeticion_T83':[ann[i] for i in sorted(hold,key=H)],'intervalos_FIT_separados':[ann[i] for i in sorted(remaining,key=H)],'educar_155191':[str(u['group']) for u in eg],'dev_T122':[g for g,_,_ in pairs for side in (0,1)]}
    src=collections.defaultdict(dict)
    for f in [hist,educ,dev]:
        for co,model,mode,rs in json.loads(f.read_text()):src[co,model][mode]=rs
    res={'hypothesis':'retrospective descriptive clean minus static/wrong source WER; clustering, not a preregistered significance claim','cohorts':{}}
    for (co,model),arms in src.items():
        assert len(groups[co])==len(arms['original'])
        res['cohorts'].setdefault(co,{})[model]=intervals(None,groups[co],arms,('static','wrong_source'),'pages_in_one_recording' if co=='educar_155191' else 'recordings')
    out.write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
