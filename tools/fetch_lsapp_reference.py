import hashlib, json, pathlib, urllib.request, zipfile, pickletools, io, re, os
import torch
from safetensors.torch import save_file
ROOT=pathlib.Path('out'); ROOT.mkdir(exist_ok=True)
REV='88c0c49908a953fc359d03eb8ad1e26a274a62f1'
prefix='https://raw.githubusercontent.com/midusi/lsapp/'+REV+'/sign-language-api-src/checkpoints/'
files={'checkpoint_22_epochs.tar':('908efb91a03f89315bbaee3a4b5e00a06a6e2608',59308227),'vocab.pth':('63db5456e9c0c4e4011724985ed461ef1d85d30e',193775)}
meta={'revision':REV,'sources':{}}
for fn,(sha,n) in files.items():
    with urllib.request.urlopen(prefix+fn,timeout=120) as r:b=r.read(n+1)
    assert len(b)==n and hashlib.sha1(f'blob {n}\0'.encode()+b).hexdigest()==sha
    pathlib.Path(fn).write_bytes(b)
    meta['sources'][fn]={'git_blob_sha1':sha,'sha256':hashlib.sha256(b).hexdigest(),'bytes':n}
ck=torch.load('checkpoint_22_epochs.tar',map_location='cpu',weights_only=True)
sd=ck['model_state_dict']
assert all(isinstance(t,torch.Tensor) for t in sd.values())
save_file({k:t.detach().cpu().contiguous() for k,t in sd.items()},str(ROOT/'lsapp.safetensors'))
meta['tensor_shapes']={k:list(v.shape) for k,v in sd.items()}
meta['checkpoint']={k:float(ck[k]) for k in ('epoch','train_loss','val_loss') if k in ck}
# Vocabulary: inspect pickle opcodes as data only. Do not execute pickle or torchtext object.
with zipfile.ZipFile('vocab.pth') as z:
    p=[name for name in z.namelist() if name.endswith('/data.pkl')]
    assert len(p)==1
    ops=list(pickletools.genops(z.read(p[0])))
# Record only opcode/value, no execution; reconstruct exact word table locally.
(ROOT/'vocab_ops.json').write_text(json.dumps([[op.name, arg.decode('latin1') if isinstance(arg,bytes) else arg,pos] for op,arg,pos in ops],ensure_ascii=False),encoding='utf-8')
meta['vocab_ops']=len(ops)
(ROOT/'manifest.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
print('Verified source hashes, extracted tensors',len(sd),'vocab ops',len(ops))
print('generator',meta['tensor_shapes'].get('generator.weight'),flush=True)
