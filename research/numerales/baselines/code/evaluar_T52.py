"""Funciones originales de evaluación T52 utilizadas por aggregate.py."""
import re, unicodedata
from collections import Counter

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
