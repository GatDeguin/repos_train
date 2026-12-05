"""Diagnóstico local de checkpoints privados, sobre archivos del propietario. Solo exporta agregados.
Uso: OPENBLAS_NUM_THREADS=1 python evaluar_T52.py DIR_CON_ZIPS salida.json
Los módulos net_numpy, tokenizer y visual se importan desde el ZIP histórico T102 verificado.
"""
import csv, hashlib, io, itertools, json, math, os, platform, re, resource, sys, tempfile, time, unicodedata, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

H=lambda x:hashlib.sha256(x if isinstance(x,bytes) else x.encode()).hexdigest()
EXPECTED={
'SLT_LSA_T102_evidencia.zip':'3f12290b7f529b530e99300baf1a9d0d93c55e36abc4eff1815b159e545bc9f6',
'SLT_LSA_T52_CAL_pesos_evidencia_privada.zip':'3907e9afd35005ff5a99e70a64bfa594e73a25f6a73671186d7383121b442590',
'SLT_LSA_T73D_evidencia_20261203.zip':'7cc1b6bc63f99f37ce978fff202d81ab7e4d14e7c0ef1cf08f4ad9b015df4395',
'SLT_LSA_T83_predicciones_privadas.zip':'201c3cafb55bdf2d3a0e1c699d9d3a3bd682130d958721629aafd580a752af5f',
**{f'SLT_LSA_T73D_poses_{i:02}_of_04.zip':v for i,v in enumerate([
'889b311704ca3c4900dcb682716d02bcc16761586c0929a51264f41e6868594b',
'096b74493b9ed8288737d9afbdaf8082834a690200cd878d677c0c350ac851bc',
'712ddba1aa1221f20591218779dd1ebb58f0973661a9bb2bec4558d4bfdcca64',
'723cff5a8f24dec9e856c96bc3466c7eedf386417f96f1e6dabecab245052440'],1)}
}
MODES=('original','static','shuffle','reverse','zero','blank','wrong_source')
MODELS=('511203_ce_raw','511204_ce_raw')
def norm(x):
    return ' '.join(unicodedata.normalize('NFC',x).lower().split())
def distance(a,b):
    last=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1):
            current.append(min(current[-1]+1,last[j]+1,last[j-1]+(x!=y)))
        last=current
    return last[-1]
def similar(a,b):
    aa=norm(a).split();bb=norm(b).split()
    return 1-distance(aa,bb)/max(1,len(aa),len(bb))
def mark(s):
    words=re.findall(r'\d+(?:[.,]\d+)*|[^\W\d_]+',norm(s))
    neg=set("no nunca jamás tampoco ni sin nada nadie ninguno ninguna ningunas ningunos ningún".split())
    cardinal={w:i for i,w in enumerate('cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro veinticinco veintiséis veintisiete veintiocho veintinueve'.split())}
    tens={w:n for w,n in zip('treinta cuarenta cincuenta sesenta setenta ochenta noventa'.split(),range(30,100,10))}
    # Omit adjacent fragments of a larger named number.
    large=lambda w:w in {'mil','millón','millones','cien','ciento'} or w.endswith(('cientos','cientas'))
    out=[];i=0
    while i<len(words):
        w=words[i];start=i;i+=1
        if w[0].isdigit():
            out.append(w if any(c in w for c in '.,') else str(int(w)));continue
        if w in tens:
            n=tens[w]
            if i+1<len(words) and words[i]=='y' and words[i+1] in cardinal and 1<=cardinal[words[i+1]]<10:
                n+=cardinal[words[i+1]];i+=2
        elif w in cardinal and w!='uno':n=cardinal[w]
        else:continue
        if (start and large(words[start-1])) or (i<len(words) and large(words[i])):continue
        out.append(str(n))
    return Counter(out),bool(set(words)&neg)
def disjoint(a,b):
    return float(a['end'])<=float(b['start']) or float(b['end'])<=float(a['start'])
def ratio(a,b):
    d=[float(x['end'])-float(x['start']) for x in (a,b)]
    return max(d)/min(d)
def grouped(ids,ann):
    g=defaultdict(list)
    for i in ids:g[ann[i]['video_ref']].append(i)
    return g
def bank_config(ids, all_rows, ann):
    out=[];donors={}
    for g,rows in grouped(ids,ann).items():
        rows=sorted(rows,key=H);others=sorted([k for k in all_rows if ann[k]['video_ref']==g and k not in rows],key=H)
        for j,k in enumerate(rows):
            candidates=rows[j+1:]+rows[:j]+others
            donors[k]=next((z for z in candidates if disjoint(ann[z],ann[k])),None)
        options=[]
        for k,z in itertools.combinations(rows,2):
            a,b=ann[k],ann[z];r=ratio(a,b)
            if r<=1.25 and disjoint(a,b) and mark(a['text'])!=mark(b['text']):
                options.append((r,H(k+'|'+z),k,z))
        used=[]
        for _,_,k,z in sorted(options):
            if all(disjoint(ann[x],ann[y]) for x in (k,z) for y in used):
                used.extend((k,z));out.append((k,z))
    return donors,out
def screen(rows):
    facts=Counter();lens=Counter()
    for ref,hyp in rows:
        r,h=norm(ref),norm(hyp);rn,rneg=mark(ref);hn,hneg=mark(hyp)
        lens.update(word_edits=distance(r.split(),h.split()),ref_words=len(r.split()),pred_words=len(h.split()),char_edits=distance(r,h),ref_chars=len(r),
                    exact=int(h==r),emitted=int(bool(h)))
        facts.update(ref_numbers=sum(rn.values()),out_numbers=sum(hn.values()),
                     omitted_numbers=sum((rn-hn).values()),added_numbers=sum((hn-rn).values()),
                     clips_with_ref_numbers=int(bool(rn)),clips_with_out_numbers=int(bool(hn)),
                     exact_number_multiset_on_refs=int(bool(rn) and rn==hn),ref_negative=int(rneg),out_negative=int(hneg),
                     negative_omitted=int(rneg and not hneg),negative_added=int(hneg and not rneg))
    return {'n':len(rows),**lens,'wer':lens['word_edits']/max(1,lens['ref_words']),'cer':lens['char_edits']/max(1,lens['ref_chars']),
      'coverage':lens['emitted']/len(rows) if rows else None,'conditional_sentence_exact':lens['exact']/lens['emitted'] if lens['emitted'] else None,**facts}
def run(root,outfile):
    from metrics_t52 import scores
    t0=time.perf_counter()
    for name,h in EXPECTED.items():
        with (root/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==h,name
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(root/'SLT_LSA_T102_evidencia.zip') as z:
        modules=['net_numpy','tokenizer','visual']
        for name in modules:
            (Path(tmp)/(name+'.py')).write_bytes(z.read('forced_facts/'+name+'.py'))
        sys.path.insert(0,tmp)
        from net_numpy import NumpyNet
        from tokenizer import Tokenizer
        from visual import pose,change,features
        sys.path.pop(0)
    with zipfile.ZipFile(root/'SLT_LSA_T52_CAL_pesos_evidencia_privada.zip') as z:
        fitcal={r['id']:r['episode'] for k in ['fit','cal'] for r in json.loads(z.read(k+'_acquisition.json'))}
        token=Tokenizer(z.read('text.model'));hashes={name:H(z.read(name+'.safetensors')) for name in MODELS}
        nets={name:NumpyNet.from_bytes(z.read(name+'.safetensors')) for name in MODELS}
        assert all(hashes[k]==json.loads(z.read('frozen.json'))['models'][k]['sha256'] for k in MODELS)
    with zipfile.ZipFile(root/'SLT_LSA_T73D_evidencia_20261203.zip') as z:
        mf=json.loads(z.read('fit_manifest.json'))
        rows={r['id'] for r in mf['rows'] if r['split']=='train'}
        ann={r['id']:r for r in csv.DictReader(io.TextIOWrapper(z.open('source_inputs/annotations.csv'),encoding='utf8')) if r['split']=='train'}
    with zipfile.ZipFile(root/'SLT_LSA_T83_predicciones_privadas.zip') as z:
        hist=json.loads(z.read('private_predictions.json'))['predictions']
    seen=grouped(fitcal,ann);held={i for i in rows if ann[i]['video_ref'] not in seen}
    novel={i for i in rows-held-fitcal.keys() if all(disjoint(ann[i],ann[j]) for j in seen[ann[i]['video_ref']])}
    assert len(held)==41 and len(novel)==72 and held==set(hist[MODELS[1]]['original'])
    cohorts={'repeticion_T83':sorted(held,key=H),'intervalos_FIT_separados':sorted(novel,key=H)}
    configs={co:bank_config(ids,rows,ann) for co,ids in cohorts.items()}
    needed=novel|held|{q for d,_ in configs.values() for q in d.values() if q is not None}
    data={};receipts={}
    for name in EXPECTED:
        if '_poses_' not in name:continue
        with zipfile.ZipFile(root/name) as z:
            for file in z.namelist():
                if not file.startswith('pose_cache/receipts/'):continue
                r=json.loads(z.read(file));i=r['spec']['clip_id']
                if i not in needed:continue
                raw=z.read('pose_cache/objects/'+r['sha256'])
                assert H(raw)==r['sha256'] and len(raw)==r['bytes'] and r['spec']['split']=='train'
                receipts[i]=H(raw);data[i]=pose(raw)
    assert set(data)==needed
    print('bank verified',len(data),{c:len(cfg[1]) for c,cfg in configs.items()},flush=True)
    results={'protocol_sha256':H((Path(__file__).with_name('protocolo_T52.json')).read_bytes()),'archive_sha256':EXPECTED,
             'model_sha256':hashes,'raw_pose_sha256_list':H('\n'.join(i+':'+receipts[i] for i in sorted(needed))),
             'annotation_sha256':mf['annotation_sha256'],'numpy':np.__version__,'python':platform.python_version(),'modes':MODES,
             'decoder':'old frozen greedy, limit 123, no blank guard','bertscore':None,'signer_ids_verified':False,'cohorts':{}}
    private_pairs=[]
    for co,ids in cohorts.items():
        d,pairs=configs[co];g=grouped(ids,ann)
        rr={'n':len(ids),'groups':len(g),'ids_sha256':H('\n'.join(ids)),'pair_n':len(pairs),'pair_ids_sha256':H('\n'.join(i+'|'+j for i,j in pairs)),'donor_sha256':H('\n'.join(i+'|'+str(d[i]) for i in sorted(ids))),'models':{}}
        for model,net in nets.items():
            result={};original={};rr['models'][model]=result
            for mode in MODES:
                predictions={};elapsed=[];eoses=0;parity=0
                for i in ids:
                    if mode=='wrong_source' and not d[i]:continue
                    start=time.perf_counter();q=change(data[i],mode,i,data.get(d[i]));context=net.encode(features(q));tokens,eos=net.greedy(context)
                    hyp=token.decode(tokens);eoses+=int(eos);elapsed.append(1000*(time.perf_counter()-start));predictions[i]=hyp
                    if mode=='original' and co=='repeticion_T83':
                        archived=hist[model][mode][i];assert archived['token_ids']==tokens and archived['eos']==eos
                        parity+=1
                if mode=='original':original=predictions
                valid=list(predictions);comparisons=[(ann[i]['text'],predictions[i]) for i in valid];m=screen(comparisons)
                if os.environ.get('SLT_PRIVATE_BERT_INPUT'):
                    private_pairs.append([co,model,mode,comparisons])
                m.update(scores(comparisons));m.update(eos=eoses,missing=len(ids)-len(valid),same_as_clean=sum(v==original[i] for i,v in predictions.items()),
                                      p50_ms=float(np.percentile(elapsed,50)),p95_ms=float(np.percentile(elapsed,95)),original_historical_parity=parity)
                if mode=='original':m['groups']={H(k)[:16]:screen([(ann[i]['text'],predictions[i]) for i in gg]) for k,gg in g.items()}
                st=Counter()
                for a,b in pairs:
                    st['reserved']+=1
                    if a not in predictions or b not in predictions:continue
                    st['admitted']+=1
                    u=similar(predictions[a],ann[a]['text'])-similar(predictions[a],ann[b]['text'])
                    v=similar(predictions[b],ann[b]['text'])-similar(predictions[b],ann[a]['text'])
                    st['individually_prefer_own']+=int(u>1e-8)+int(v>1e-8)
                    st['individual_ties']+=int(abs(u)<=1e-8)+int(abs(v)<=1e-8)
                    st['reciprocal']+=int(u>1e-8 and v>1e-8);st['joint']+=int(u+v>1e-8)
                m['forced_evaluation_of_free_generations']=dict(st);result[mode]=m
        results['cohorts'][co]=rr;print(co,'decoded',flush=True)
    results.update(wall_seconds=time.perf_counter()-t0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   test_used=False,promotion=False,physical_camera=False,hardware=platform.machine(),openblas_threads=os.environ.get('OPENBLAS_NUM_THREADS'))
    private_path=os.environ.get('SLT_PRIVATE_BERT_INPUT')
    if private_path:
        fd=os.open(private_path,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(fd,'w') as stream:json.dump(private_pairs,stream,ensure_ascii=False)
    outfile.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
