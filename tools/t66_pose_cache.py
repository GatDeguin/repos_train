"""Private, revision-pinned raw-pose cache. No download or corpus bundled.
A first-use SHA256 pin is transport provenance, not an independent source checksum.
Use only with a frozen, authorized TRAIN manifest; never put the cache in Git.
"""
from __future__ import annotations
import contextlib, dataclasses, hashlib, json, os, re, tempfile
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

HEX40=re.compile(r'[0-9a-f]{40}\Z'); HEX64=re.compile(r'[0-9a-f]{64}\Z')
TOKEN=re.compile(r'[A-Za-z0-9_.-]{1,180}\Z')

@dataclasses.dataclass(frozen=True)
class Spec:
    dataset:str; revision:str; clip_id:str; split:str; source_uri:str
    expected_sha256:str|None=None
    expected_gitsha:str|None=None
    expected_size:int|None=None
    def __post_init__(self):
        if not all(TOKEN.fullmatch(x) and x not in ('.','..') for x in (self.dataset,self.clip_id)):
            raise ValueError('unsafe identifier')
        if not HEX40.fullmatch(self.revision) or self.split!='train':raise ValueError('only pinned TRAIN allowed')
        uri=urlsplit(self.source_uri)
        if uri.scheme!='https' or not uri.hostname or uri.username or uri.password or uri.query or uri.fragment:
            raise ValueError('HTTPS source without credentials/query required')
        if self.revision not in uri.path.split('/'):
            raise ValueError('source URI must contain pinned revision as a path segment')
        if self.expected_sha256 is not None and not HEX64.fullmatch(self.expected_sha256):raise ValueError('sha256')
        if self.expected_gitsha is not None and not HEX40.fullmatch(self.expected_gitsha):raise ValueError('gitsha')
        if self.expected_size is not None and self.expected_size<=0:raise ValueError('size')
    @property
    def key(self):
        return hashlib.sha256(json.dumps(dataclasses.asdict(self),sort_keys=True,separators=(',',':')).encode()).hexdigest()

def digests(b):
    return hashlib.sha256(b).hexdigest(),hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()

def atomic(path:Path, b:bytes):
    fd,name=tempfile.mkstemp(prefix='.partial-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(b);f.flush();os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

@contextlib.contextmanager
def lock(path):
    with open(path,'a+b') as f:
        if os.name=='nt':
            import msvcrt
            f.seek(0,os.SEEK_END)
            if f.tell()==0:f.write(b'\0');f.flush()
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_LOCK,1)
            try:yield
            finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX)
            try:yield
            finally:fcntl.flock(f,fcntl.LOCK_UN)

class Cache:
    def __init__(self,root,manifest:list[Spec],max_bytes=40*1024*1024):
        self.root=Path(root).expanduser().resolve();self.max_bytes=int(max_bytes)
        if self.max_bytes<=0:raise ValueError('max_bytes')
        if any((p/'.git').exists() for p in (self.root,*self.root.parents)):
            raise ValueError('private cache must be outside Git worktrees')
        self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.manifest={s.key:s for s in manifest}
        if len(self.manifest)!=len(manifest):raise ValueError('duplicate manifest key')
        ident={(s.dataset,s.revision,s.clip_id) for s in manifest}
        if len(ident)!=len(manifest):raise ValueError('conflicting manifest identity')
        for n in ('objects','receipts','locks'):
            p=self.root/n;p.mkdir(exist_ok=True,mode=0o700)
            if p.is_symlink():raise ValueError('symlink directory')
    def _valid(self,s,b,receipt=None):
        if not isinstance(b,bytes) or not (0<len(b)<=self.max_bytes):raise ValueError('invalid blob size/type')
        sha,git=digests(b)
        if s.expected_size is not None and s.expected_size!=len(b):raise ValueError('size differs from manifest')
        if s.expected_sha256 is not None and sha!=s.expected_sha256:raise ValueError('sha256 differs from manifest')
        if s.expected_gitsha is not None and git!=s.expected_gitsha:raise ValueError('gitsha differs from manifest')
        if receipt is not None and (receipt['sha256']!=sha or receipt['gitsha']!=git or receipt['bytes']!=len(b)):
            raise ValueError('blob differs from first-use receipt')
        return sha,git
    def obtain(self,spec:Spec,fetch:Callable[[Spec],bytes],validate:Callable[[bytes],None]):
        if self.manifest.get(spec.key)!=spec:raise PermissionError('not in frozen TRAIN manifest')
        rpath=self.root/'receipts'/(spec.key+'.json')
        with lock(self.root/'locks'/(spec.key+'.lock')):
            receipt=None
            if rpath.exists():
                receipt=json.loads(rpath.read_text('utf8'))
                if receipt['spec']!=dataclasses.asdict(spec) or not HEX64.fullmatch(receipt['sha256']):
                    raise ValueError('invalid receipt identity')
                obj=self.root/'objects'/receipt['sha256']
                if obj.exists() and obj.stat().st_size<=self.max_bytes:
                    try:
                        b=obj.read_bytes();self._valid(spec,b,receipt);validate(b)
                    except (ValueError,OSError):pass
                    else:return b,{'status':'hit',**receipt}
            recovering=receipt is not None
            b=fetch(spec);sha,git=self._valid(spec,b,receipt);validate(b)
            obj=self.root/'objects'/sha
            atomic(obj,b)
            if receipt is None:
                receipt={'spec':dataclasses.asdict(spec),'sha256':sha,'gitsha':git,'bytes':len(b),
                         'integrity':'predeclared' if spec.expected_sha256 or spec.expected_gitsha else 'first_use_pin'}
                atomic(rpath,(json.dumps(receipt,sort_keys=True)+'\n').encode())
            return b,{'status':'repaired' if recovering else 'downloaded',**receipt}
