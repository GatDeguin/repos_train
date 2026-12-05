"""Evaluate isolated numeral generation. Plaintext and landmark data stay private."""
import argparse,json,os,re,unicodedata
from pathlib import Path
import numpy as np
from evaluar_T52 import mark,screen,norm
from metrics_t52 import scores
LABELS='uno dos tres cuatro cinco seis siete ocho nueve diez'.split()
def explicit_markers(h):
 vals,neg=mark(h)
 vals['1']+=len(re.findall(r'\buno\b',h))
 return +vals,neg
def run(p,public,bert_input):
 all_sets=json.loads(p.read_text())
 result={}; bdata=[]
 for model,j in all_sets.items():
  result[model]={}
  for cond,rows in j.items():
   assert len(rows)==len({r['id'] for r in rows})==10
   pairs=[(LABELS[r['id']-1],r['prediction']) for r in rows]
   bdata.append(['HandUp-num-1to10',model,cond,pairs])
   counters={'exact_value_only':0,'correct_numeric_token':0,'correct_with_extra_numbers':0,'wrong_numeric_tokens':0,'wrong_number_rows':0,'numeric_omissions':0,'extra_non_numeral_material_rows':0,'negation_insertions':0,'emitted':0}
   rec=[]
   for r,(ref,hyp) in zip(rows,pairs):
    normhyp=norm(hyp)
    tokens=re.findall(r'[^\W\d_]+|\d+',normhyp,flags=re.UNICODE)
    v=str(r['id']); nums,neg=explicit_markers(normhyp)
    only=len(tokens)==1 and (tokens[0]==v or tokens[0]==ref)
    has=nums[v]>0
    outside=sum(ct for value,ct in nums.items() if value!=v)
    extra_material=any(t not in LABELS and not t.isdecimal() for t in tokens)
    counters['exact_value_only']+=only;counters['correct_numeric_token']+=has
    counters['correct_with_extra_numbers']+=bool(has and outside)
    counters['wrong_numeric_tokens']+=outside;counters['wrong_number_rows']+=bool(outside)
    counters['numeric_omissions']+=not has;counters['extra_non_numeral_material_rows']+=extra_material
    counters['negation_insertions']+=neg;counters['emitted']+=bool(normhyp)
    rec.append({'value':r['id'],'correct_value_only':only,'value_in_hypothesis':has,'extra_numeric_tokens':outside,'extra_non_numeral_material':extra_material})
   original_screen=screen(pairs); agg={k:original_screen[k] for k in ('n','wer','cer','word_edits','char_edits','ref_chars','ref_words','coverage','conditional_sentence_exact','exact')}
   ts=[r['decoder_ms'] for r in rows];acc=counters['exact_value_only'];n=counters['emitted']
   result[model][cond]={**agg,**scores(pairs),**counters,'abstentions':len(rows)-n,'conditional_value_precision':acc/n if n else None,'decoder_ms_p50':float(np.median(ts)),'decoder_ms_p95':float(np.quantile(ts,.95)),'per_value':rec}
 public.write_text(json.dumps({'bank':'10 isolated numbers, HandUp single-source validation; one clip per value, signer identities unverified','value_marker':'Explicit uno or 1, Spanish 2–10 or digits; un and una excluded as determiners; historical parser also checks for extraneous values','extra_non_numeral_material_definition':'any letter token outside uno..diez. This flags foreign lexical content; not a formal referent annotation.','by_model':result},indent=2))
 fd=os.open(bert_input,os.O_CREAT|os.O_TRUNC|os.O_WRONLY,0o600)
 with os.fdopen(fd,'w') as f:json.dump(bdata,f,ensure_ascii=False)
if __name__=='__main__':
 ap=argparse.ArgumentParser()
 for k in ('predictions','public','bert_input'):ap.add_argument(k,type=Path)
 a=ap.parse_args();run(a.predictions,a.public,a.bert_input)
