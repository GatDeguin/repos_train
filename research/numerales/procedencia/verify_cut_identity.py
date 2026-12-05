"""Full SHA-256 for positively matched LSA64 CUT training members (signer 001, repetition 001). Do not decode or save video, never request other members."""
import concurrent.futures,hashlib,html,http.cookiejar,json,re,struct,sys,urllib.parse as q,urllib.request as u,zlib
from pathlib import Path
root,local=map(Path,sys.argv[1:])
records=json.loads((root/'matches_cut.json').read_text())
matches={names[0]:i for i,names in records.items() if names}
assert len(matches)==18 and all(re.fullmatch(r'all_cut/\d{3}_001_001.mp4',x) for x in matches)
b=(root/'cut_central.bin').read_bytes();i=0;rows=[]
while (i:=b.find(b'PK\x01\x02',i))>=0:
    method=struct.unpack_from('<H',b,i+10)[0]
    crc,cl,ul=struct.unpack_from('<III',b,i+16);nl,ex,cm=struct.unpack_from('<HHH',b,i+28);pos=struct.unpack_from('<I',b,i+42)[0]
    name=b[i+46:i+46+nl].decode('utf-8',errors='replace');i+=46+nl+ex+cm
    if name in matches:rows.append((name,pos,method,cl,ul,crc))
assert len(rows)==18
first='https://drive.google.com/uc?id=18VuWBAxHaSBbO7wx57kQVre78FN7GYzQ&export=download'
op=u.build_opener(u.HTTPCookieProcessor(http.cookiejar.CookieJar()))
with op.open(first,timeout=30) as r: raw=r.read(8192);endpoint=r.geturl()
if b'download-form' in raw:
    s=raw.decode('utf8'); action=html.unescape(re.search(r'<form[^>]*action="([^"]+)"',s)[1]);endpoint=action+'?'+q.urlencode(dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)"',s)))
elif not raw.startswith(b'PK\x03\x04'):raise ValueError('No public download')
def verify(row):
    name,pos,method,cl,ul,crc=row
    hdrsize=30+len(name.encode('utf-8'))
    # Read the local header first so a request cannot extend into the next member.
    def chunk(start,size):
        req=u.Request(endpoint,headers={'Range':f'bytes={start}-{start+size-1}'})
        with op.open(req,timeout=40) as rep:
            if rep.status!=206 or rep.headers['Content-Range'].split('/')[0]!=f'bytes {start}-{start+size-1}':
                raise ValueError((rep.status,rep.headers))
            return rep.read(size)
    header=chunk(pos,hdrsize);nl,ex=struct.unpack_from('<HH',header,26)
    assert header[:4]==b'PK\x03\x04' and header[30:30+nl].decode()==name
    comp=chunk(pos+30+nl+ex,cl)
    data=zlib.decompress(comp,-15) if method==8 else comp
    assert len(data)==ul and zlib.crc32(data)==crc
    id=matches[name]; files=[p for split in ('alignment','development') if (p:=local/split/'B'/(id+'.mp4')).is_file()]
    assert len(files)==1
    h=hashlib.sha256(data).hexdigest()
    assert hashlib.sha256(files[0].read_bytes()).hexdigest()==h
    return {'id':id,'historical_file':name,'bytes':len(data),'sha256':h}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    rows=list(ex.map(verify,rows))
(root/'sha256_cut_matches.json').write_text(json.dumps(rows,indent=2))
print('byte-identical matches',len(rows))
