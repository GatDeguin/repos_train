"""Materializa únicamente los diez numerales de validación en la carpeta privada."""
from argparse import ArgumentParser
import hashlib,json,shutil
from pathlib import Path
from urllib.request import Request,urlopen
def main(manifest,dest):
 dest.mkdir(parents=True,exist_ok=True)
 rows=json.loads(manifest.read_text())
 assert [r[0] for r in rows]==list(range(1,11))
 for i,word,url,oid,sha,n in rows:
  with urlopen(Request(url,headers={'User-Agent':'slt-lsa-validation'}),timeout=45) as r:data=r.read()
  assert len(data)==n and hashlib.sha256(data).hexdigest()==sha
  assert hashlib.sha1(b'blob '+str(n).encode()+b'\x00'+data).hexdigest()==oid
  (dest/f'{i:02d}.mp4').write_bytes(data)
 shutil.copyfile(manifest,dest/'manifest.json')
if __name__=='__main__':
 ap=ArgumentParser();ap.add_argument('manifest',type=Path);ap.add_argument('dest',type=Path)
 a=ap.parse_args();main(a.manifest,a.dest)
