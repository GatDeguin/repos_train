import hashlib,json,zipfile,statistics,sys,collections,pathlib
H=lambda b:hashlib.sha256(b).hexdigest()
ROOT=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path('/mnt/data')
IDS={'t49':15683015974,'t49r':15681194346,'t41':15670114468}
DIGEST={'t49':'eb7566d7e3d7cde28caf85d5fdabdfb6315cb306489b6d59747fb14f90428017','t49r':'46c6c0c31af9c49a351c54cbc2e0a340b52cad67dc42e3c3fbc6be9ab7d12073','t41':'d3b7810efcdf03f21df35241297396f31a6eac972a345ec168ce7a4ce1919f28'}
Z={k:zipfile.ZipFile(ROOT/f'github-actions-artifact-{v}.zip') for k,v in IDS.items()}
def read(k,n):return json.loads(Z[k].read(n))
def ep(i):return i.rsplit('_',1)[0]
def mean(x):return statistics.mean(x) if x else None
out={'id':'T131','scope':'retrospective audit of previously evaluated historical DEV; no training, test, model selection, raw coordinates or semantic claim','artifacts':{},'t49':{},'t41':{},'t49r':{}}
for k,z in Z.items():
 digest=H((ROOT/f'github-actions-artifact-{IDS[k]}.zip').read_bytes()); assert digest==DIGEST[k],(k,digest)
 checks=[]
 for n in z.namelist():
  if n.endswith('SHA256SUMS.json'):
   base=n.rsplit('/',1)[0]+'/' if '/' in n else ''
   manifest=read(k,n)
   for f,h in manifest.items():
    actual=H(z.read(base+f)); assert actual==h,(k,f);checks.append(f)
 out['artifacts'][k]={'id':IDS[k],'sha256':digest,'verified_members':len(checks),'members':len(z.namelist())}
def score(pairs,matrices):
 assert len(pairs)==len(matrices); by=collections.defaultdict(list); rows=[]
 for pair,m in zip(pairs,matrices):
  assert ep(pair[0])==ep(pair[1]);a=m[0][0]-m[0][1];b=m[1][1]-m[1][0];g=(a+b)/2;c=(a-b)/2
  # Strict reciprocal iff interaction exceeds absolute common text preference.
  assert (a>0 and b>0)==(g>abs(c))
  row={'a':a,'b':b,'interaction':g,'bias':c,'strict':a>0 and b>0,'ceiling':g>0,'bias_blocked':g>0 and not(a>0 and b>0)}; rows.append(row);by[ep(pair[0])].append(row)
 def agg(r):return {'n':len(r),'strict':sum(x['strict'] for x in r),'oracle_bias_ceiling':sum(x['ceiling'] for x in r),'bias_blocked':sum(x['bias_blocked'] for x in r),'mean_abs_bias':mean([abs(x['bias']) for x in r]),'mean_abs_interaction':mean([abs(x['interaction']) for x in r])}
 return {**agg(rows),'per_recording':{k:agg(v) for k,v in sorted(by.items())}},rows
r=read('t49','audit_t49/report.json');pairs=r['pairs']; assert len(pairs)==119 and len({i for p in pairs for i in p})==238
for key,v in r['results'].items():
 if 'matrices' not in v:continue
 q,rows=score(pairs,v['matrices']); q['reported_strict']=v['association']['strict'];q['generation']={k:v['generation'][k] for k in ('wer','bleu4','exact','distinct_predictions')};out['t49'][key]=q
# T41 used exactly the same ordered pairs. No score rescaling comparison across objectives.
for n in Z['t41'].namelist():
 if n.endswith('_dev.json') and n.startswith('s'):
  v=read('t41',n); assert [x['ids'] for x in v['rows']]==pairs
  q,rows=score(pairs,[x['matrix'] for x in v['rows']]);q['reported_strict']=v['summary']['strict'];q['supported_pairs']=sum(x['supported'] for x in v['rows']);out['t41'][n.removesuffix('_dev.json')]=q
# Matched wrong-clip: distinguish likelihood changes from generation changes. No use of labels in adjustment.
for n in Z['t49r'].namelist():
 if not n.endswith('_wrong_clip_generation.json'):continue
 k=n.removesuffix('_wrong_clip_generation.json');a=read('t49r',k+'_original.json');b=read('t49r',n);c=read('t49r',k+'_wrong_clip_nll.json');aa={x['id']:x for x in a['rows']};bb={x['id']:x for x in b['rows']};cc={x['id']:x for x in c['rows']};assert len(aa)==len(bb)==len(cc)==238 and aa.keys()==bb.keys()==cc.keys();by=collections.defaultdict(list)
 for i,x in aa.items():
  y=bb[i];z=cc[i];assert x['ref_sha256']==y['ref_sha256'] and x['ref_words']==y['ref_words'] and ep(i)==ep(z['wrong_id']) and i!=z['wrong_id'];by[ep(i)].append((x['pred_sha256']!=y['pred_sha256'],y['edit']-x['edit'],z['margin'],x['ref_words']))
 def agg(rows):return {'n':len(rows),'changed':sum(x[0] for x in rows),'original_better_edit':sum(x[1]>0 for x in rows),'wrong_better_edit':sum(x[1]<0 for x in rows),'nll_original_better':sum(x[2]>0 for x in rows),'nll_better_but_same_output':sum(x[2]>0 and not x[0] for x in rows),'mean_nll_margin':mean([x[2] for x in rows]),'wer_delta_wrong_minus_original':sum(x[1] for x in rows)/sum(x[3] for x in rows)}
 out['t49r'][k]={**agg([x for rows in by.values() for x in rows]),'per_recording':{k:agg(v) for k,v in sorted(by.items())},'original_metrics':{k:a['summary'][k] for k in ('wer','cer','chrfpp','bleu4','exact','distinct_predictions')}}
print(json.dumps(out,indent=2,sort_keys=True))
