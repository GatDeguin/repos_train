"""Index public labels and links supplied by the UNCuyo LSA dictionary; no media downloaded."""
import argparse, concurrent.futures, json, re, sys
from html.parser import HTMLParser
from urllib.parse import urlparse, urljoin
from urllib.request import Request,urlopen
from xml.etree import ElementTree as ET
from pathlib import Path

BASE='https://www.diccionariodigitallsa.com/'
class Catalog(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links=set();self.images=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='a' and a.get('href'):self.links.add(urljoin(BASE,a['href']))
        if tag=='img':
            src=a.get('src','')
            alt=a.get('alt','').strip()
            if 'static.wixstatic.com/media/' in src and alt:
                self.images.append((alt,src))
def read(url):
    try:
        with urlopen(Request(url,headers={'User-Agent':'SLT-LSA-research/1.0 (public educational dictionary metadata)'}),timeout=15) as r:return r.read(6000000).decode('utf8')
    except (ValueError,OSError) as e:
        print('source_error',url,type(e).__name__,str(e)[:100],file=sys.stderr);return ''
def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args()
    ix=Catalog();ix.feed(read(BASE));pages={u for u in ix.links if urlparse(u).netloc==urlparse(BASE).netloc and '#' not in u}
    # Wix exposes the sitemap index as public metadata.
    def mapurls(u):
        x=read(u)
        if not x:return []
        try:return [e.text for e in ET.fromstring(x).iter() if e.tag.endswith('}loc') and e.text]
        except ET.ParseError:return []
    for u in mapurls(BASE+'sitemap.xml'):
        if urlparse(u).netloc!=urlparse(BASE).netloc:continue
        if u.endswith('.xml'):pages.update(x for x in mapurls(u) if urlparse(x).netloc==urlparse(BASE).netloc)
        else:pages.add(u)
    pages.add(BASE+'n');pages.discard(BASE)
    def parse(u):
        h=Catalog();h.feed(read(u));return [(u,alt,src) for alt,src in h.images if 'gif' in (alt+' '+src).lower()]
    records=[]
    with concurrent.futures.ThreadPoolExecutor(3) as ex:
        for part in ex.map(parse,sorted(pages)):records.extend(part)
    a.out.write_text(json.dumps(records,ensure_ascii=False,indent=2))
    print('pages',len(pages),'GIF entries',len(records))
    for page,label,url in records:
        if re.search(r'(^|\W)(YO|NOSOTR[OA]S?|USTED(ES)?|VOS|ELLOS|ELLAS?|ÉL|PERSONA(S)?|NIÑ[OA]S?|MES(ES)?|MÉDICOS?|M[OÓ]NEDAS?|LIBROS?|NUM)(\W|$)',label,re.I):
            print('SOURCE',json.dumps([page,label,url],ensure_ascii=False))
    if not records:raise SystemExit('Publisher metadata unavailable')
if __name__=='__main__':main()
