"""Compare hashes of open clips with CRC32 and uncompressed size in a publisher archive central directory (no test video opened)."""
import pathlib,json,zlib,urllib.request as u,urllib.parse as p,http.cookiejar,re,struct,html,sys
from collections import defaultdict
src=pathlib.Path(sys.argv[1])
out=pathlib.Path(sys.argv[2]); out.mkdir(exist_ok=True,parents=True)
def advertised(path,id):
 op=u.build_opener(u.HTTPCookieProcessor(http.cookiejar.CookieJar()))
 first=f'https://drive.google.com/uc?id={id}&export=download'
 with op.open(first,timeout=30) as resp:
  raw=resp.read(8192);endurl=resp.geturl()
 if b'download-form' in raw:
  s=raw.decode()
  url=html.unescape(re.search(r'<form[^>]*action="([^"]+)"',s).group(1))
  fields=dict(re.findall(r'<input type="hidden" name="([^"]+)" value="([^"]*)"',s))
  endpoint=url+'?'+p.urlencode(fields)
 elif raw.startswith(b'PK\x03\x04'):endpoint=endurl
 else:raise RuntimeError(f'No public download form: {endurl}')
 with op.open(u.Request(endpoint,headers={'Range':'bytes=-750000'}),timeout=40) as resp:
  if resp.status!=206:raise ValueError((resp.status,resp.headers))
  blob=resp.read()
 (out/(path+'_central.bin')).write_bytes(blob)
 return blob
def index(blob):
 i=0;d=defaultdict(list)
 while (i:=blob.find(b'PK\x01\x02',i))!=-1:
  crc,_,size=struct.unpack_from('<III',blob,i+16);n,ex,cm=struct.unpack_from('<HHH',blob,i+28)
  name=blob[i+46:i+46+n].decode('utf8',errors='replace')
  i+=46+n+ex+cm
  if name.lower().endswith('.mp4'):d[(crc,size)].append(name)
 if sum(map(len,d.values()))!=3200: raise ValueError(f'partial central directory: {sum(map(len,d.values()))}')
 return d
if __name__=='__main__':
 archive_name,id,output=sys.argv[3:]
 central=out/(archive_name+'_central.bin')
 blob=central.read_bytes() if central.exists() else advertised(archive_name,id)
 d=index(blob); result={}
 for split in ('alignment','development'):
  for f in (src/split/'B').glob('*.mp4'):
   data=f.read_bytes();result[f.stem]=d.get((zlib.crc32(data),len(data)),[])
 (out/output).write_text(json.dumps(result,indent=2))
 print(sum(map(len,result.values())),result)
