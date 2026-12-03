"""Package immutable private pose cache shards; never writes inside a Git tree."""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, tempfile, zipfile
from t66_pose_cache import Spec, digests

def sha(b): return hashlib.sha256(b).hexdigest()

def pack(manifest, expected, cache, out, shard):
    manifest = pathlib.Path(manifest); raw_manifest = manifest.read_bytes()
    if sha(raw_manifest) != expected: raise ValueError('manifest pin mismatch')
    d = json.loads(raw_manifest)
    if d['schema'] != 't73-lineage-fit-diagnostic-v1' or len(d['rows']) != 352:
        raise ValueError('unexpected fixed FIT cohort')
    if shard not in (1,2,3,4): raise ValueError('shard must be 1 to 4')
    cache, out = pathlib.Path(cache).resolve(), pathlib.Path(out).resolve()
    if any((p/'.git').exists() for p in (out,*out.parents)):
        raise ValueError('private export must be outside Git')
    out.mkdir(parents=True,exist_ok=True,mode=0o700); out.chmod(0o700)
    final = out/f'SLT_LSA_T73D_poses_{shard:02d}_of_04.zip'
    if final.exists(): raise FileExistsError('preserve existing completed shard')
    selected = sorted(d['rows'],key=lambda r:r['id'])[(shard-1)*88:shard*88]
    entries = {}; objects = {}; receipts = {}
    for r in selected:
        spec = Spec(dataset='lsat',revision=d['revision'],clip_id=r['id'],split='train',
                    source_uri=r['pose_url'],expected_sha256=r.get('expected_sha256'),expected_size=r.get('expected_size'))
        receipt_path = cache/'receipts'/(spec.key+'.json')
        receipt_raw = receipt_path.read_bytes(); rec = json.loads(receipt_raw)
        if rec['spec']['clip_id'] != r['id'] or rec['spec']['source_uri'] != spec.source_uri:
            raise ValueError('receipt identity mismatch')
        object_path = cache/'objects'/rec['sha256']; b = object_path.read_bytes()
        a,g = digests(b)
        if a != rec['sha256'] or g != rec['gitsha'] or len(b) != rec['bytes']:
            raise ValueError('source object integrity mismatch')
        if spec.expected_sha256 and spec.expected_sha256 != a:
            raise ValueError('predeclared source bytes changed')
        name = 'pose_cache/objects/'+a; entries[name]=a; objects[name]=object_path
        name = 'pose_cache/receipts/'+receipt_path.name; entries[name]=sha(receipt_raw);receipts[name]=receipt_raw
    descriptor = {'shard':shard,'shards':4,'clips':88,'total_clips':352,'manifest_sha256':expected,
                  'scope':'Private original poses for historically exposed FIT-only development',
                  'blind_validation':False,'promotion':False,'test_access':False}
    fd,temp = tempfile.mkstemp(prefix='.shard-',suffix='.part',dir=out);os.close(fd)
    try:
        with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for n,p in sorted(objects.items()): z.write(p,n)
            for n,b in sorted(receipts.items()): z.writestr(n,b)
            z.writestr('fit_manifest.json',raw_manifest); entries['fit_manifest.json']=expected
            desc=(json.dumps(descriptor,indent=2)+'\n').encode();z.writestr(f'cache_shard_{shard:02d}.json',desc)
            entries[f'cache_shard_{shard:02d}.json']=sha(desc)
            z.writestr(f'SHA256SUMS_shard_{shard:02d}.json',json.dumps(entries,indent=2)+'\n')
        with zipfile.ZipFile(temp) as z:
            for n,h in entries.items():
                if sha(z.read(n)) != h: raise ValueError('archive member verification failed')
        os.replace(temp,final)
    finally:
        if os.path.exists(temp):os.unlink(temp)
    with final.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    result={**descriptor,'file':str(final),'bytes':final.stat().st_size,'sha256':digest,'verified_members':len(entries)}
    (out/f'cache_shard_{shard:02d}_receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('manifest','manifest-sha256','cache','out'):p.add_argument('--'+n,required=True)
    p.add_argument('--shard',type=int,required=True)
    a=p.parse_args();pack(a.manifest,a.manifest_sha256,a.cache,a.out,a.shard)
