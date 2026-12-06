"""Obtain explicitly labeled dictionary clips. No item from any reserved bank."""
import argparse,concurrent.futures,gzip,hashlib,json,re,urllib.request
from pathlib import Path
import adquirir
NAMES={'Cuaderno':['Hay / Estar / Tener','No hay / No estar / No tener','Entender','No entender','Gustar','No gustar'],'HandUp':['No entiendo','Gustar']}
UNC=[('b-4','20250803122408','ENTENDER.gif'),('1-7','20250803103758','NO- GUSTAR.gif')]
def main():
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);a=p.parse_args();a.work.mkdir(exist_ok=True,parents=True)
    for src,words in NAMES.items():
        adquirir.LABELS[src]=words
        directory=a.work/src;directory.mkdir(exist_ok=True)
        rows=adquirir.source_table(src,a.work)
        with concurrent.futures.ThreadPoolExecutor(4) as ex: receipts=list(ex.map(lambda r:adquirir.acquire(r,directory),rows))
        (directory/'source.json').write_text(json.dumps(receipts,indent=2,ensure_ascii=False)+'\n')
    receipts=[];directory=a.work/'UNCuyo';directory.mkdir(exist_ok=True)
    for i,(slug,stamp,label) in enumerate(UNC):
        page=f'https://web.archive.org/web/{stamp}id_/https://www.diccionariodigitallsa.com/{slug}'
        data=adquirir.get(page)
        if data[:2]==b'\x1f\x8b':data=gzip.decompress(data)
        files=dict(re.findall(r'"fileName":"([^"]+)"[^}]*?"name":"([^"]+)"',data.decode('utf-8')))
        name=files[label];assert re.fullmatch(r'012694_[a-zA-Z0-9]+~mv2.gif',name)
        url='https://static.wixstatic.com/media/'+name
        content=adquirir.get(url);assert content[:6] in (b'GIF87a',b'GIF89a')
        (directory/(str(i)+'.gif')).write_bytes(content)
        receipts.append(dict(source='UNCuyo',label=label,page=page,page_sha256=hashlib.sha256(data).hexdigest(),url=url,sha256=hashlib.sha256(content).hexdigest(),bytes=len(content)))
    (directory/'source.json').write_text(json.dumps(receipts,indent=2,ensure_ascii=False)+'\n')
if __name__=='__main__':main()
