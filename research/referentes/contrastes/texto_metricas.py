"""Calculate corpus text metrics for the two frozen generators; raw outputs stay private."""
import argparse,hashlib,json,re,sys,unicodedata
from pathlib import Path
import numpy as np
from neg_referencias import regular
from neg_evaluar import ROWS
from prefijo_referencias import WORDS
from sacrebleu.metrics import BLEU,CHRF

def norm(s):
    return ' '.join(re.findall(r'[^\W_]+',unicodedata.normalize('NFC',s).casefold()))

def distance(a,b):
    d=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        old=d;d=[i]
        for j,y in enumerate(b,1): d.append(min(d[-1]+1,old[j]+1,old[j-1]+(x!=y)))
    return d[-1]

def main():
    p=argparse.ArgumentParser()
    for k in ['root','code','weights','private','out']:p.add_argument(k,type=Path)
    a=p.parse_args();sys.path.insert(0,str(a.code))
    from tokenizer import Tokenizer
    from net_numpy import NumpyNet
    from visual import change,features
    sp=Tokenizer((a.weights/'text.model').read_bytes())
    panels={'franja':('poses',[('Cuaderno',i) for i in range(3)],WORDS[:3]),'saludo':('prefijo_poses',[('HandUp',i) for i in range(6)],WORDS),'polaridad':('neg_poses',[(s,i) for s,i,v,k in ROWS],['entender','no entiendo','gustar','no gustar']),'polaridad_recorte':('recorte_poses',[(s,i) for s,i,v,k in ROWS],['entender','no entiendo','gustar','no gustar'])}
    bleu=BLEU(tokenize='13a',smooth_method='exp',effective_order=False);chrf=CHRF(char_order=6,word_order=2,beta=2);out={};b_data=[]
    for ck in ('511203_ce_raw','511204_ce_raw'):
        w=(a.weights/(ck+'.safetensors')).read_bytes()
        assert hashlib.sha256(w).hexdigest()==json.loads((a.weights/'frozen.json').read_text())['models'][ck]['sha256']
        net=NumpyNet.from_bytes(w)
        for panel,(directory,sources,refs) in panels.items():
            if panel=='franja':
                # Exactly match the time-grid classifier in referencias.py.
                qs=[]
                for s,i in sources:
                    v=dict(np.load(a.root/directory/s/f'{i}.npz')); ix=np.rint(np.linspace(0,len(v['t'])-1,48)).astype(int)
                    qs.append((v['xy'][ix],v['mask'][ix],v['t'][ix],v['t'][-1]+np.median(np.diff(v['t']))))
            else:qs=[regular(dict(np.load(a.root/directory/s/f'{i}.npz')),48) for s,i in sources]
            out.setdefault(panel,{})[ck]={}
            for mode in ('original','static','shuffle','reverse','blank','zero','wrong_source'):
                hyps=[]
                for i,q in enumerate(qs):
                    k=(i+1)%3 if panel=='franja' else (i+3)%6 if panel=='saludo' else i^1
                    seed=('saludo' if panel=='franja' else 'pref' if panel=='saludo' else 'pol')+str(i)
                    z=net.encode(features(change(q,mode,seed,qs[k])))
                    hyps.append(norm(sp.decode(net.greedy(z,limit=123)[0])))
                refs=list(map(norm,refs));pairs=list(zip(refs,hyps));b_data.append([panel,ck,mode,pairs]);nword=sum(len(r.split()) for r in refs);nchar=sum(len(r) for r in refs)
                out[panel][ck][mode]=dict(n=len(refs),reference_words=nword,reference_characters_including_spaces=nchar,wer_pct=100*sum(distance(r.split(),h.split()) for r,h in pairs)/nword,cer_pct=100*sum(distance(r,h) for r,h in pairs)/nchar,chrf_pp=chrf.corpus_score(hyps,[refs]).score,bleu=bleu.corpus_score(hyps,[refs]).score,exact=sum(h==r for r,h in pairs))
    out['settings']=dict(bleu=str(bleu.get_signature()),chrfpp=str(chrf.get_signature()),reference='Quotation of each official glossary label, one per clip. Free-output metrics impose exact morphological form. No sentence translations supplied by the source.',normalization='Unicode NFC, casefold, letters and digits retained, whitespace normalized; CER includes spaces.')
    a.out.write_text(json.dumps(out,indent=2)+'\n');a.private.write_text(json.dumps(b_data,ensure_ascii=False))
if __name__=='__main__':main()
