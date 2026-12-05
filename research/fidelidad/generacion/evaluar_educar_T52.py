"""Generación libre sobre todas las unidades congeladas de Educ.ar 155191.
Uso: python evaluar_educar_T52.py DIR_ZIPS geometry.npz units_private.json SHA_UNITS DIR_PRIVADO salida.json
Solo salida.json está destinada al registro público.
"""
import hashlib,json,os,sys,tempfile,time,platform,resource,zipfile
from pathlib import Path
import numpy as np
from evaluar_T52 import H, EXPECTED, MODELS, MODES, screen, norm
from metrics_t52 import scores

def run(root,geopath,unitpath,unitsha,priv,outpath):
    start=time.perf_counter();contents=unitpath.read_bytes()
    assert H(contents)==unitsha
    us=json.loads(contents);units=us if isinstance(us,list) else us['units']
    assert units and all(isinstance(u['text'],str) and u['text'].strip() for u in units)
    for name in ['SLT_LSA_T102_evidencia.zip','SLT_LSA_T52_CAL_pesos_evidencia_privada.zip']:
        assert H((root/name).read_bytes())==EXPECTED[name]
    with tempfile.TemporaryDirectory() as tmp,zipfile.ZipFile(root/'SLT_LSA_T102_evidencia.zip') as z:
        for name in ['net_numpy','tokenizer','visual']:
            (Path(tmp)/(name+'.py')).write_bytes(z.read('forced_facts/'+name+'.py'))
        sys.path.insert(0,tmp)
        from net_numpy import NumpyNet
        from tokenizer import Tokenizer
        from visual import change,features
        sys.path.pop(0)
    with zipfile.ZipFile(root/'SLT_LSA_T52_CAL_pesos_evidencia_privada.zip') as z:
        token=Tokenizer(z.read('text.model'));nets={name:NumpyNet.from_bytes(z.read(name+'.safetensors')) for name in MODELS}
        hashes={name:H(z.read(name+'.safetensors')) for name in MODELS}
        assert all(hashes[k]==json.loads(z.read('frozen.json'))['models'][k]['sha256'] for k in MODELS)
    geo=np.load(geopath,allow_pickle=False);x,m,t=geo['xy'],geo['mask'],geo['t']
    assert x.shape==(1640,104,2) and m.shape==(1640,104) and np.array_equal(t,np.arange(105*8,310*8)/8)
    units=sorted(units,key=lambda q:(q['start'],q['end']))
    sequence=[];donors=[];qual=[];refs=[];summ=[]
    for i,u in enumerate(units):
        a,b=float(u['start']),float(u['end'])
        assert 105<=a<b<=310
        indices=np.flatnonzero((t>=a)&(t<b));refs.append(u['text'])
        donors.append(next((j%len(units) for j in range(i+1,i+len(units)) if units[j%len(units)]['start']>=b or units[j%len(units)]['end']<=a),None))
        if not len(indices): sequence.append(None);qual.append(False);continue
        sample=indices[np.rint(np.linspace(0,len(indices)-1,48)).astype(int)]
        q=(x[sample].copy(),m[sample].copy(),t[sample]-t[sample[0]],b-a)
        sequence.append(q);qual.append(bool(np.any(q[0][q[1]])))
        summ.append({'unit':i,'grid_frames':len(indices),'shoulder_frames':int((m[indices,11]&m[indices,12]).sum()),
                     'hand_frames':int(m[indices,33:75].any(1).sum()),'face_frames':int(m[indices,75:].any(1).sum())})
    res={'resource':155191,'protocol_sha256':H(Path(__file__).with_name('protocolo_educar_T52.json').read_bytes()),
         'reference_file_sha256':unitsha,'source_video_sha256':'a3479c14ececf52458929a0d79860e0d30056b79751076d35dc6a35b108ddc1d',
         'geometry_sha256':H(geopath.read_bytes()),'model_sha256':hashes,'unit_n':len(units),'unit_geometry':summ,
         'donor_indices':donors,'bert_score':None,'tests':0,'signer_verified_across_sets':False,'camera_measured':False,
         'decoder_uses_text_at_input':False,'promotion':False,'models':{}}
    private_inputs=[]
    private_outputs=[]
    for name,net in nets.items():
        models={};res['models'][name]=models;original=[]
        for mode in MODES:
            hyps=[];tim=[];finished=0;guard_filtered=0;missing=0
            for i,q in enumerate(sequence):
                donor=sequence[donors[i]] if donors[i] is not None else None
                if q is None or mode=='wrong_source' and donor is None:
                    hyps.append('');missing+=1;continue
                tic=time.perf_counter()
                q_mode=change(q,mode,'educar-155191-'+str(i),donor)
                guard_filtered+=int(not np.any(q_mode[0][q_mode[1]]))
                tokens,eos=net.greedy(net.encode(features(q_mode)))
                hyp=token.decode(tokens);finished+=int(eos);hyps.append(hyp);tim.append((time.perf_counter()-tic)*1000)
            if mode=='original':original=hyps
            pairs=list(zip(refs,hyps));result=screen(pairs);result.update(scores(pairs))
            result.update(n= len(units),missing_source_or_donor=missing,decoder_eos=finished,
                          same_as_clean=sum(a==b for a,b in zip(hyps,original)),distinct_hypotheses=len(set(hyps)),
                          experimental_guard_abstain=missing+guard_filtered,
                          p50_ms=float(np.percentile(tim,50)) if tim else None,p95_ms=float(np.percentile(tim,95)) if tim else None)
            models[mode]=result
            private_inputs.append(['educar_155191',name,mode,pairs])
            private_outputs.extend([{'i':i,'id':units[i]['id'],'model':name,'mode':mode,'hyp':h} for i,h in enumerate(hyps)])
    res.update(wall_seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,numpy=np.__version__,python=platform.python_version())
    priv.mkdir(mode=0o700,exist_ok=True,parents=True)
    for fname,obj in [('educar_bert_input.private.json',private_inputs),('educar_outputs.private.json',private_outputs)]:
        with os.fdopen(os.open(priv/fname,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),'w') as f:json.dump(obj,f,ensure_ascii=False)
    outpath.write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')
if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4],Path(sys.argv[5]),Path(sys.argv[6]))
