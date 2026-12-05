"""Metadata-only replay. Usage: python check.py annotation.csv output_directory.
Run with pinned T123 and its original research and tools import paths available.
"""
from pathlib import Path
import collections,csv,functools,hashlib,json,sys,os,time
import t123_clip_first_transfer as exp

csv_path,out=map(Path,sys.argv[1:])
b=exp.b
sha=lambda bytes_:hashlib.sha256(bytes_).hexdigest()
source_sha=sha(csv_path.read_bytes())
assert source_sha=='4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb'
with csv_path.open(encoding='utf-8-sig',newline='') as file:
    rows=[row for row in csv.DictReader(file) if row['split'] in ('train','dev')]
for row in rows:
    row['pose_url']=b.cat.url_t(row['pose_file'],'pose')
b.H=functools.lru_cache(None)(b.H)
b.textvec=functools.lru_cache(None)(b.textvec)
start=time.perf_counter()
tr,v=exp.choose(rows)
groups=exp.RESERVED
pair_hash=b.H('\n'.join(a['id']+'|'+c['id'] for _,pp in groups for a,c in pp))
assert pair_hash=='9e3d333b83353672f062cffd957752b1817f847235c327e82f07bb6deca11771'
payload=[{'group':g,'pairs':p} for g,p in groups]
private=out/'t122panel.private.json';os.umask(0o077);private.write_text(json.dumps(payload,ensure_ascii=False))
summary={'commit':'f22e1815627cc45f9ce5a7e0bb2037dfc70a8205','source_annotation_sha256':source_sha,
 'catalog_rows_considered':dict(collections.Counter(r['split'] for r in rows)),'training_ids':len(tr),'training_groups':len({r['video_ref'] for r in tr}),
 'training_ids_sha256':b.H('\n'.join(r['id'] for r in tr)),'development_ids':len(v),'development_ids_sha256':b.H('\n'.join(r['id'] for r in v)),
 'development_groups':len({r['video_ref'] for r in v}),'disjoint_train_dev_groups':not {r['video_ref'] for r in tr}&{r['video_ref'] for r in v},
 'fixed_pairs':sum(len(p) for _,p in groups),'groups_with_fixed_pairs':len(groups),'fixed_pair_sha256':pair_hash,
 'private_receipt_sha256':sha(private.read_bytes()),'elapsed_seconds':time.perf_counter()-start,'models_fitted':0,'poses_read':0,'predictions_computed':0,
 'test_rows_used':0,'official_catalog_scope':'Annotation file hashed in full and CSV rows filtered TRAIN/DEV before selection; zero TEST projections, labels used, scores or media.'}
(out/'t123_metadata_preflight.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
print('verified',summary['training_ids'],summary['development_ids'],summary['fixed_pairs'],pair_hash)
