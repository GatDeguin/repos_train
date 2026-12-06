"""Replay de los clasificadores congelados en tres fuentes ya abiertas. Requiere sus ZIP originales."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import tempfile
import time
import zipfile

import numpy as np
import torch

FILES = {
    'LSA64_V6_2_Windows_UTF8.zip': 'e0ff0ff1412ad8b72e3a3ab911ea6e5fedf8f7633c71b746345470b929bff2e3',
    'LSA64_V6_2_experimento_RGB_128.zip': 'd1f3f63f24da32b8c8a888b5bc7925c372a5ff49c7309fe29ff78b945bab5f04',
    'LSA64_T1_codificador_temporal_auditoria.zip': 'd0dd82a4392a80d0ba7a4db8903eb2ce7aa00a3b7812eae5091fe0007ec1ef4b',
    'LSA64_T1_validacion_RGB_256_y_orden.zip': '0dbbc114645d94382998444aca36311e3161b4b1fb1ebbfde7c6076ed212aa28',
    'LSA64_T2_auditoria_completa.zip': '7e8cbb8a80a98a914480238ba35447aaae03e587cba2411ab9b03cef2f26b8c6',
    'LSA64_T3_corpus_completo_recuperacion_corporal.zip': '8029c99b7b5222f367773dad6cf53fc70a1b4cc6ee1a8170e85f6555250b0ebb',
}
MODES = ['original','blank','zero','static','reverse','shuffle']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def restore(args, work):
    for name, expected in FILES.items():
        path = next(d/name for d in (args.base_zips,args.research_zips) if (d/name).exists())
        assert digest(path)==expected, name
        with zipfile.ZipFile(path) as z:
            z.extractall(work/'lsa_iter_v62' if name.startswith('LSA64_V6_2_Windows') else work)
    sys.path.insert(0, str(work/'t2_study'))
    sys.path.insert(0, str(work/'t4_study'))
    import fresh_eval as f
    import fallback as b
    def net(folder, filename, selection, key):
        path = work/folder/filename
        assert digest(path)==selection[key]
        return b.loadnet(path)
    t2sel = read(work/'t3_study/selection.json')
    t3sel = read(work/'t4_study/t3_selection.json')
    body = read(work/'t4_study/fallback_selection.json')
    n2 = net('t3_study','t2_scratch.safetensors',t2sel,'selected_weight_sha256')
    n3 = net('t4_study','t3_full.safetensors',t3sel,'weight_sha256')
    b1 = net('t3_study','body.safetensors',body,'old_body_sha256')
    b2 = net('t4_study','body_full.safetensors',body,'weight_sha256')
    assert t3sel['selected']['anchor']=='T2' and t3sel['selected']['weight']==.25
    return f,b, n2,n3,b1,b2,body['selected']['rule']


def predict(rows, bundle):
    from features import sample,blocks
    f,b,n2,n3,b1,b2,rule = bundle
    p = f.prior
    if any(blocks(*sample(x,m))[0] is not None for _,x,m,_ in rows):
        fs,v,*_ = p.feats(rows)
        bs,bv = p.baseline(rows,fs,v,f.base)
        ps,pv = p.mix(f.norm(f.old.score_blocks(fs)),v,bs,bv,.25)
    else:
        bs = np.zeros((len(rows),64))
        bv = np.zeros(len(rows),bool)
        for i,(_,x,m,_) in enumerate(rows):
            try:
                raw,_ = f.base.prepare(x[:,p.PRESET], m[:,p.PRESET])
            except ValueError:
                continue
            bs[i] = f.norm(f.base.logits(raw)[None])[0]
            bv[i] = True
        ps,pv = bs,bv
    x,m,_,tv = f.tensorize(rows)
    x,m = torch.from_numpy(x),torch.from_numpy(m)
    t1,v1 = p.mix(ps,pv,f.norm(f.predict(f.nets[0],x,m)),tv,.25)
    t2,v2 = p.mix(t1,v1,f.norm(f.predict(n2,x,m)),tv,.5)
    t3,v3 = p.mix(t2,v2,f.norm(f.predict(n3,x,m)),tv,.25)
    bx,bm,_,body_valid = b.tensors(rows)
    evidence = b.evidence(b1,b2,torch.from_numpy(bx),torch.from_numpy(bm))
    ok = b.accept(evidence,body_valid & ~v1,rule)
    recovered = t1.copy()
    recovered[ok] = evidence[0][ok]
    models = {'stable':(bs,bv),'best_RGB':(ps,pv),'T1':(t1,v1),'T2':(t2,v2),'T3':(t3,v3),
              'T1_body':(recovered,v1|ok)}
    return {k:[(np.argsort(-v,kind='stable')[:5]+1).tolist() if yes else []
               for v,yes in zip(scores,admitted)] for k,(scores,admitted) in models.items()}


def score(ranks, truth):
    ks = {str(k):sum(t is not None and t in r[:k] for t,r in zip(truth,ranks)) for k in (1,3,5)}
    emit = sum(bool(r) for r in ranks)
    macro = []
    for t in {y for y in truth if y is not None}:
        tp = sum(t==y and bool(r) and t==r[0] for y,r in zip(truth,ranks))
        macro.append(2*tp/(truth.count(t)+sum(bool(r) and r[0]==t for r in ranks)))
    return {'n':len(ranks),'top_k':ks,'emite':emit,'abstenciones':len(ranks)-emit,'cobertura':emit/len(ranks),
            'precision_condicional':ks['1']/emit if emit else None,'macro_f1':float(np.mean(macro)) if macro else None}


def dataset(source, folder, reference, rows, expected, bundle):
    prev = read(reference)
    table = prev['results']['original']['stable']['per_label']
    selected = [s for s in rows if s['label'] in table and (source=='horas' or table[s['label']]['expected'] is not None)]
    assert len(selected)==(2 if source=='horas' else 10)
    receipts = prev['input_receipts'] if source=='horas' else {x['id']:x for x in read(folder/'extraction.json')['rows']}
    labels = [s['label'] for s in selected]
    truth = [table[label]['expected'] for label in labels]
    from core import SPANISH
    cls = {s.casefold():i+1 for i,s in enumerate(SPANISH)}
    assert all(t==cls.get(label) for label,t in zip(labels,truth))
    samples = {}
    inputs = {}
    for row in selected:
        key = row['id']
        rec = receipts[key]
        path = folder/(key+'.npz')
        source_sha = rec.get('sha256') or row.get(expected+'_sha256')
        inputs[key] = {'sha256_video':source_sha, 'sha256_npz':digest(path) if path.exists() else None}
        if not path.exists():
            assert rec.get('abstain_reason')=='fewer_than_12_frames'
            continue
        if expected:
            assert source_sha==row[expected+'_sha256']
        with np.load(path,allow_pickle=False) as data:
            x,m = data['xy'],data['mask']
        assert x.shape==(len(m),75,2) and m.shape==(len(x),75) and m.dtype==bool
        assert len(x)==(rec['input_frames'] if source=='horas' else rec['source_frames_resampled'])
        samples[key] = (x,m)
    outputs = {}
    for mode in MODES:
        transformed = []
        keys = []
        rng = np.random.default_rng(1918)
        for row in rows:
            key = row['id']
            if key not in receipts: continue
            n = receipts[key].get('source_frames_resampled',receipts[key].get('input_frames',0))
            if not n: continue
            ix = np.arange(n)
            if mode=='shuffle': ix = rng.permutation(ix)
            if key not in samples: continue
            if mode=='static': ix = np.full(n,n//2)
            if mode=='reverse': ix = ix[::-1]
            orig,mask = samples[key]
            x,m = orig[ix].copy(),mask[ix].copy()
            if mode in ('zero','blank'): x[:]=0
            if mode=='blank': m[:]=False
            # tensorize/tensors convert this field to an unused annotation. It is constant across classes.
            transformed.append(('001_000_000',x,m,None))
            keys.append(key)
        start = time.perf_counter()
        results = predict(transformed,bundle)
        elapsed = time.perf_counter()-start
        out = {}
        for method,ranked in results.items():
            by_id = dict(zip(keys,ranked))
            full = [by_id.get(row['id'],[]) for row in selected]
            if method in ('stable','best_RGB'):
                previous = prev['results'][mode][method]['per_label']
                assert all(p==previous[s]['top5'] for s,p in zip(labels,full)), (source,mode,method)
            metrics = score(full,truth)
            metrics['por_clase'] = {label: {'emite':bool(r), 'rango_verdadero_en_top5':1+r.index(t) if t in r else None}
                                    for label,t,r in zip(labels,truth,full)}
            out[method] = metrics
        out['segundos_inferencia_seis_variantes'] = elapsed
        outputs[mode] = out
    return {'controles':outputs, 'entradas':inputs,'referencia_previa_sha256':digest(reference)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base_zips','research_zips','manifest','baseline_reports','handup','suenaletras',
                 'hours','hour_report','out'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        bundle=restore(args,Path(temporary))
        torch.set_num_threads(2)
        rows=[r for r in read(args.manifest) if r['split']=='development' and r['presentation']!='simultaneous_three_panes']
        groups={}
        for name,folder,report,group,side in [
            ('handup_historico',args.handup,args.baseline_reports/'v62_rgb_handup.json',rows,'B'),
            ('suenaletras',args.suenaletras,args.baseline_reports/'v62_rgb_suenaletras.json',rows,'A'),
            ('horas',args.hours,args.hour_report,read(args.hours/'entradas.json'),None)
        ]:
            groups[name]=dataset(name,folder,report,group,side,bundle)
        out={'archivos_sha256':FILES,'regla_corporal':bundle[-1],'fuentes':groups,
             'numpy':np.__version__,'torch':torch.__version__,'max_rss_kib_linux':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')

if __name__=='__main__':
    main()
