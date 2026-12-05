"""Inspect public Educ.ar landing and download metadata. No video or subtitles logged."""
from html.parser import HTMLParser
import hashlib
import html
import json
import re
from urllib.parse import urljoin, urlsplit
import requests

SOURCE = 'https://www.educ.ar/recursos/154655/juanito-y-la-luna-en-lsa'
def clean(url):
    p=urlsplit(url)
    return p.scheme+'://'+p.netloc+p.path if p.netloc else p.path

class Fields(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths=set()
        self.attributes=set()
        self.scripts=set()
    def handle_starttag(self,tag,attrs):
        for k,val in attrs:
            if not val:continue
            if k in ('href','src','action','data-src','content') or k.startswith('data-'):
                if any(x in val.lower() for x in ('mp4','attachment','download','descarga','youtube','video','backend','/api','vimeo','cdn','content/')):
                    if len(val)<600 and not val.startswith(('javascript:','data:','<')):
                        self.paths.add((tag,k,clean(urljoin(SOURCE,val))))
            if tag in ('button','video','source','track','iframe','form'):
                self.attributes.add((tag,k))
            if tag=='script' and k=='src':self.scripts.add(clean(urljoin(SOURCE,val)))
def probe(url=SOURCE):
    r=requests.get(url,timeout=(12,30));print('T102 page',r.status_code,clean(r.url),len(r.content),hashlib.sha256(r.content).hexdigest())
    data=r.text
    fields=Fields();fields.feed(data)
    print('T102 paths',json.dumps(sorted(fields.paths)[:120],ensure_ascii=True))
    print('T102 assets',json.dumps(sorted(fields.scripts)[:25],ensure_ascii=True))
    print('T102 tags',json.dumps(sorted(fields.attributes)))
    # Inspect URLs and names of attachment fields only. Skip page text and captions.
    for pattern in (r'https?[^\s"\'<>]+?\.(?:mp4|m3u8|vtt|srt)',r'[^\s"\'<>]{0,60}(?:get-attachment|download/|descargar/)[^\s"\'<>]{1,80}'):
        hits=set(re.findall(pattern,data.replace('\\/','/'),flags=re.I))
        print('T102 matches',json.dumps(sorted(clean(html.unescape(v)) for v in hits)[:50]))
    for m in re.finditer(r'(?:descarga de video|DESCARGAR RECURSO)',data,re.I):
        snippet=data[max(m.start()-380,0):m.start()]
        print('T102 link_context',re.sub(r'>[^<]*<','><',snippet)[-340:])
if __name__=='__main__':
    probe()
