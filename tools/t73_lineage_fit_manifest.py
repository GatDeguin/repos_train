"""A separate, non-promotable FIT diagnostic; never releases old reservations.

The global historical reservation union remains empty for admission. This
contract starts from authenticated LSA64-only weights and uses a fixed, already
exposed LSA-T FIT cohort. Its outputs cannot estimate generalization.
"""
from __future__ import annotations
import argparse, collections, concurrent.futures, hashlib, json, pathlib, zipfile
import train_data as data
from t66_pose_cache import Cache, Spec, atomic
from t41_temporal_downloads import PacedDownloader

REV = '2d50746aac2d6640a5d955e26264424b93401a28'
ANNOT = '4c22709b73110c615763eeb3152cf8e6a803f3c345363f2a07f4f2f29b6f32fb'
COHORT = 'b00097392e95f1b8d24522ad4dc8b35949f5f3f9d492c8d174bf8296ce208940'
FIT_IDS = '120850b6a665a8b3282ee3e9c835ffd13cc3f2709c89df925056102ae13c6ffa'
PARENT = '1fedb106a7ea9ce16ff1ca59afe3a49213dded972a31a4b3ba4875d6eb44d6f6'
FROZEN = 'a20e4c7182953488f3fd77a3e9dc467359a80467b511f9571378bfe51baf5a48'

def sha(b): return hashlib.sha256(b).hexdigest()
def file_sha(p): return sha(pathlib.Path(p).read_bytes())
def encoded(x): return (json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()

def build(annotations, cohort, parent, roles, receipts_archive):
    raw = pathlib.Path(annotations).read_bytes()
    if sha(raw) != ANNOT or file_sha(cohort) != COHORT:
        raise ValueError('annotations or cohort provenance mismatch')
    parent = pathlib.Path(parent)
    if file_sha(parent/'protocol.json') != PARENT or file_sha(parent/'frozen.json') != FROZEN:
        raise ValueError('source parent provenance mismatch')
    p = json.loads((parent/'protocol.json').read_text())
    frozen = json.loads((parent/'frozen.json').read_text())
    if p['fit_signers'] != [1,2,3,4] or p['stage'] != 'T68-P':
        raise ValueError('unexpected source-only parent')
    c = json.loads(pathlib.Path(cohort).read_text())
    ids = sorted(r['id'] for r in c['ids']['fit'])
    if len(ids) != 352 or len(set(ids)) != 352 or sha(json.dumps(ids,separators=(',',':')).encode()) != FIT_IDS:
        raise ValueError('FIT cohort changed')
    table = {r['id']:r for r in data.read_t(raw)}
    records = {table[i]['video_ref'] for i in ids}
    if len(records) != 24 or any(table[i]['split'] != 'train' for i in ids):
        raise ValueError('cohort is not the fixed historical TRAIN cohort')
    reserved = {table[r['id']]['video_ref'] for s in ('cal','dev') for r in c['ids'][s]}
    reserved |= {r['video_ref'] for r in table.values() if r['split'] != 'train'}
    if records & reserved:
        raise ValueError('current lineage FIT/reserve recording overlap')
    history = json.loads(pathlib.Path(roles).read_text())
    if history['source_annotation_sha256'] != ANNOT or history['counts']['reserved_recordings'] != 51:
        raise ValueError('historical reservation evidence missing')
    if any(ep not in history['recording_roles'] for ep in records):
        raise ValueError('unaccounted recording')
    with zipfile.ZipFile(receipts_archive) as z:
        prior_raw = z.read('T30/ci/fit_acquisition.json')
        prior = {r['id']:r for pair in json.loads(prior_raw) for r in pair.get('files',[])}
    weights = {}
    for seed in (681203,681204):
        key = f'cross_{seed}'; name = key+'.safetensors'
        expected = frozen['models'][key]['weights_sha256']
        if file_sha(parent/name) != expected:
            raise ValueError('parent weights changed')
        weights[str(seed)] = {'file':name,'sha256':expected}
    rows = []
    for i in ids:
        r = table[i]
        q = {k:r[k] for k in ('id','video_ref','split','pose_file')}
        q.update(n_frames=int(r['n_frames']), fps=float(r['fps']), pose_url=r['pose_url'])
        q['historical_roles'] = history['recording_roles'][r['video_ref']]
        if i in prior:
            old = prior[i]
            if old['split'] != 'train' or old['frames'] != q['n_frames'] or abs(old['fps']-q['fps']) > .05:
                raise ValueError('prior source receipt does not match catalog')
            q.update(expected_sha256=old['sha256'], expected_size=old['bytes'])
        rows.append(q)
    return {
        'schema':'t73-lineage-fit-diagnostic-v1', 'scope':'historical_lineage_fit_diagnostic',
        'revision':REV, 'annotation_sha256':ANNOT, 'annotations_sha256':ANNOT,
        'fit_only':True, 'historically_exposed':True, 'blind_validation':False,
        'promotion':False, 'test_access':False, 'global_reservations_are_not_released':True,
        'cohort_source_protocol_sha256':COHORT, 'fit_ids_sha256':FIT_IDS,
        'source_parent_protocol_sha256':PARENT, 'source_parent_frozen_sha256':FROZEN,
        'source_parent_weights':weights, 'historical_roles_sha256':file_sha(roles),
        'prior_source_receipts_sha256':sha(prior_raw),
        'source_receipts_archive_sha256':file_sha(receipts_archive),
        'current_lineage_reserved_recordings':sorted(reserved),
        'epochs':6, 'seeds':[681203,681204], 'arms':['frozen','adapter','scratch','nuisance'],
        'sampling_hz':16, 'context_frames':16, 'horizons':[1,2,4], 'window_stride':8,
        'max_windows_per_clip':16, 'learning_rate':.001, 'weight_decay':.0001,
        'batch_size':64, 'loss':'smooth_l1_observed_only_beta_0.05',
        'selection':'fixed final epoch; all scores are in-sample FIT diagnostics',
        'counts':{'clips':len(rows),'recordings':len(records),'predeclared_source_sha256':sum('expected_sha256' in r for r in rows)},
        'rows':rows,
    }

def authenticate(path, expected, args):
    raw = pathlib.Path(path).read_bytes()
    if sha(raw) != expected:
        raise ValueError('frozen manifest hash mismatch')
    recomputed = build(args.annotations,args.cohort,args.parent,args.roles,args.receipts_archive)
    if raw != encoded(recomputed):
        raise ValueError('manifest does not reproduce from the fixed provenance')
    return recomputed

def acquire(manifest_path, expected_sha256, provenance_args, root, out, offline=False):
    manifest = authenticate(manifest_path, expected_sha256, provenance_args)
    import numpy as np
    from lsat_pose_bridge import decode
    specs = [Spec(dataset='lsat',revision=REV,clip_id=r['id'],split='train',source_uri=r['pose_url'],
                  expected_sha256=r.get('expected_sha256'),expected_size=r.get('expected_size')) for r in manifest['rows']]
    cache = Cache(root,specs)
    out = pathlib.Path(out).resolve()
    if any((p/'.git').exists() for p in (out,*out.parents)):
        raise ValueError('private acquisition output must be outside Git')
    out.mkdir(parents=True,exist_ok=True,mode=0o700)
    out.chmod(0o700)
    dl = PacedDownloader(requests_per_second=4,max_attempts=4,timeout=35,max_elapsed=180)
    def fetch(spec):
        if offline: raise RuntimeError('offline cache miss')
        return dl.fetch(spec.source_uri,40*1024*1024).body
    def one(item):
        row,spec = item
        def validate(raw):
            data.check_data({'dataset':'lsat'},'pose',raw)
            d = decode(raw)
            if len(d['xy']) != row['n_frames'] or abs(d['fps']-row['fps']) > .05:
                raise ValueError('source frame count or clock mismatch')
            if not np.all(d['xy'][~d['mask']] == 0):
                raise ValueError('nonzero missing geometry')
        raw,receipt = cache.obtain(spec,fetch,validate)
        d = decode(raw)
        return {'id':row['id'],'video_ref':row['video_ref'],'source_sha256':sha(raw),
                'bytes':len(raw),'frames':len(d['xy']),'fps':d['fps'],
                'manual_observations':int(d['mask'][:,33:].sum()),
                'face_observations':int(d['face_mask'].sum()),
                'status':receipt['status'],'integrity':receipt['integrity'],'cache_key':spec.key}
    results=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for n,r in enumerate(pool.map(one,zip(manifest['rows'],specs)),1):
            results.append(r)
            if n%32 == 0 or n == len(specs):
                print(json.dumps({'stage':'T73D_ACQUIRE','completed':n,'planned':len(specs),'offline':offline}),flush=True)
    receipts = encoded(results); atomic(out/'private_receipts.json',receipts)
    summary = {'stage':'T73D_original_TRAIN_acquisition','clips':len(results),
               'recordings':len({r['video_ref'] for r in results}),
               'native_frames':sum(r['frames'] for r in results),'bytes':sum(r['bytes'] for r in results),
               'manual_observations':sum(r['manual_observations'] for r in results),
               'face_observations':sum(r['face_observations'] for r in results),
               'status_counts':dict(collections.Counter(r['status'] for r in results)),
               'integrity_counts':dict(collections.Counter(r['integrity'] for r in results)),
               'source_set_sha256':sha(encoded(sorted((r['id'],r['source_sha256']) for r in results))),
               'receipts_sha256':sha(receipts),'transport':dl.snapshot(), 'offline':offline,
               'historically_exposed':True,'fit_only':True,'blind_validation':False,'promotion':False,
               'test_access':False,'raw_caption_export':False}
    (out/'aggregate.json').write_bytes(encoded(summary))
    print(json.dumps(summary,sort_keys=True),flush=True)
    return summary

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['freeze','acquire'])
    for flag in ('annotations','cohort','parent','roles','receipts-archive','manifest'):
        ap.add_argument('--'+flag,type=pathlib.Path,required=True)
    ap.add_argument('--manifest-sha256');ap.add_argument('--cache',type=pathlib.Path)
    ap.add_argument('--out',type=pathlib.Path);ap.add_argument('--offline',action='store_true')
    args=ap.parse_args()
    if args.mode == 'freeze':
        if args.manifest.exists(): raise FileExistsError('frozen manifest already exists')
        d=build(args.annotations,args.cohort,args.parent,args.roles,args.receipts_archive)
        args.manifest.parent.mkdir(parents=True,exist_ok=True);args.manifest.write_bytes(encoded(d))
        print(json.dumps({'sha256':file_sha(args.manifest),'counts':d['counts'],'scope':d['scope']}))
    else:
        if not args.manifest_sha256 or not args.cache or not args.out:ap.error('manifest hash, cache and out required')
        acquire(args.manifest,args.manifest_sha256,args,args.cache,args.out,args.offline)

if __name__ == '__main__':main()
