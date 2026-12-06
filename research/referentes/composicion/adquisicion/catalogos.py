"""Recover only selected public catalogue metadata and verify 10-byte GIF headers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
from urllib.request import Request,urlopen

INDICES={
    "v-1":"20250803123021", "v-3":"20250914232033",
    "4-1":"20260510042355", "b-4":"20260611012707",
}
TARGETS={"DOS HORAS.gif","TRES HORAS.gif","CUATRO HORAS.gif","5 HORAS.gif",
         "TERCER PISO.gif","CUARTO PISO.gif","ENTENDER.gif"}
REPO="https://raw.githubusercontent.com/SantiagoLAguirre/lsa_dicc/22b3ef97aaa4a93ac6a0b5b4aae8043983989ed2"
POLAR={"Entender","No entender","Gustar","No gustar"}


def gallery(args):
    group,ts=args
    url=f"https://web.archive.org/web/{ts}id_/https://www.diccionariodigitallsa.com/{group}"
    with urlopen(url,timeout=40) as response:
        raw=response.read()
    if raw[:2]==b'\x1f\x8b':
        raw=gzip.decompress(raw)
    text=raw.decode("utf8").replace(r'\"','"')
    entries=[]
    checked=set()
    for m in re.finditer(r'\{"itemId":"',text):
        try:
            obj,_=json.JSONDecoder().raw_decode(text[m.start():])
        except json.JSONDecodeError:
            continue
        md=obj.get("metaData",{})
        if md.get("title") not in TARGETS or obj["itemId"] in checked:
            continue
        checked.add(obj["itemId"])
        entries.append(dict(title=md["title"],item=obj["itemId"],page_id=md["link"]["data"]["pageId"],
                            url="https://static.wixstatic.com/media/"+obj["mediaUrl"],
                            width=md["width"],height=md["height"]))
    return dict(url=url,sha256_of_html=sha256(raw).hexdigest(),group=group,entries=entries)


def header(row):
    with urlopen(Request(row["url"],headers={'Range':'bytes=0-9'}),timeout=30) as r:
        buf=r.read(10)
        assert buf[:6] in [b"GIF89a",b"GIF87a"]
        x,y=struct.unpack("<HH",buf[6:])
        return dict(**row,width=x,height=y,bytes_read=len(buf),request_range="0-9",
                    status=r.status,content_range=r.headers.get("Content-Range"))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('fuentes_polaridad',type=Path)
    p.add_argument('auditoria_copias',type=Path)
    p.add_argument('salida',type=Path)
    args=p.parse_args()
    known=json.loads(args.fuentes_polaridad.read_text())
    audit=json.loads(args.auditoria_copias.read_text())
    with ThreadPoolExecutor(max_workers=4) as pool:
        unc=list(pool.map(gallery,INDICES.items()))
    with urlopen(REPO+"/data/diccionario.json",timeout=30) as f:
        gu=json.load(f)
    old={r["url"]:r for rr in known.values() for r in rr}
    experiments=[]
    for r in gu["signs"]:
        if r['nombre'] not in POLAR:
            continue
        url=REPO+"/"+r["media"]["url"]
        experiments.append(dict(label=r["nombre"],source_label=r.get("fuente"),
                                 url=url,old_sha256=old[url]["sha256"],git_blob=old[url]["oid"]))
    for g in unc:
        for r in g["entries"]:
            if r["title"]=="ENTENDER.gif":
                experiments.append(dict(label=r["title"],source_label="UNCuyo",url=r["url"],
                                         old_sha256=old[r["url"]]["sha256"]))
    with ThreadPoolExecutor(max_workers=5) as pool:
        polar=list(pool.map(header,experiments))
    out=dict(uncuyo=unc,polaridad_preexistente=polar,archivos_auditoria_previa=audit["file_entries"],
             hashes_unicos_auditoria_previa=audit["distinct_sha256"])
    args.salida.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n")

if __name__=="__main__":
    main()
