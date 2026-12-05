"""Puntuación BERTScore de entradas locales privadas: solo persiste promedios por banco/brazo."""
import hashlib,json,os,sys,time,resource,unicodedata
from pathlib import Path
from importlib.metadata import version
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
import torch
from bert_score import BERTScorer
from bert_score.utils import model2layers

def norm(x):return ' '.join(unicodedata.normalize('NFC',x).lower().split())
def main(weights,output,inputs):
    torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
    tic=time.perf_counter()
    with (weights/'model.safetensors').open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    assert sha=='876f584f15ebf14887dec17539c114bb99a032e96b9e72507a51c41e205337fc'
    data={}
    for f in inputs:
        for bank,model,mode,rows in json.loads(f.read_text()):
            assert (bank,model,mode) not in data
            data[bank,model,mode]=[(norm(h),norm(r)) for r,h in rows]
    pairs=sorted({(h,r) for rows in data.values() for h,r in rows})
    layer=model2layers['bert-base-multilingual-cased']
    scorer=BERTScorer(model_type=str(weights),num_layers=layer,batch_size=8,device='cpu',idf=False,rescale_with_baseline=False,nthreads=1,use_fast_tokenizer=False)
    ps,rs,fs=scorer.score([h for h,r in pairs],[r for h,r in pairs],batch_size=8)
    result={pair:(float(p),float(r),float(f)) for pair,p,r,f in zip(pairs,ps,rs,fs)}
    metrics={}
    for (bank,model,mode),rows in data.items():
        vals=[result[p] for p in rows]
        metrics.setdefault(bank,{}).setdefault(model,{})[mode]={'n':len(rows),'precision':sum(v[0] for v in vals)/len(rows),'recall':sum(v[1] for v in vals)/len(rows),'f1':sum(v[2] for v in vals)/len(rows)}
    output.write_text(json.dumps(dict(metrics=metrics,unique_pairs=len(pairs),model='google-bert/bert-base-multilingual-cased',sha256=sha,
        revision='3f076fdb1ab68d5b2880cb87a0886f315b8146f8',layer=layer,idf=False,baseline_rescaled=False,fast_tokenizer=False,
        device='cpu',cpu_threads=torch.get_num_threads(),seconds=time.perf_counter()-tic,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,packages={n:version(n) for n in ['torch','transformers','bert-score']}),indent=2)+'\n')
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]),[Path(x) for x in sys.argv[3:]])
