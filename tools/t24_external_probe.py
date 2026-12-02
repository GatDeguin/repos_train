"""Prospective external source probe; noncommercial research, no media publishing."""
import concurrent.futures as cf, hashlib, html, json, pathlib, re, subprocess, tempfile, urllib.parse, urllib.request
from html.parser import HTMLParser
ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=ROOT/'audit'
OUT.mkdir(exist_ok=True)
LIMIT=4*1024*1024
MAX_MEDIA=100*1024*1024
ALLOWED=('educ.ar','educar.gob.ar','educacion.gob.ar')
def allow(url):
    u=urllib.parse.urlsplit(url)
    return u.scheme=='https' and u.hostname and any(u.hostname==h or u.hostname.endswith('.'+h) for h in ALLOWED) and not u.username and not u.password and u.port in (None,443)
class Guard(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        if not allow(newurl):raise ValueError('redirect outside institutional hosts')
        return super().redirect_request(req,fp,code,msg,headers,newurl)
OPENER=urllib.request.build_opener(Guard())
def open_url(url,method='GET',headers=None):
    if not allow(url):raise ValueError('outside institutional hosts')
    req=urllib.request.Request(url,headers={'User-Agent':'Research metadata verification/1.0',**(headers or {})},method=method)
    return OPENER.open(req,timeout=20)
def limited(r,n):
    b=r.read(n+1)
    if len(b)>n:raise ValueError('size limit')
    return b
def sha(b):return hashlib.sha256(b).hexdigest()
class Extract(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.links=set();self.tracks=[];self.embeds=[];self.text=[]
    def handle_starttag(self,t,a):
        a=dict(a)
        if t=='track':self.tracks.append({k:a[k] for k in ('src','srclang','kind','label') if k in a})
        if t=='iframe' and a.get('src'):self.embeds.append(a['src'])
        for k,v in a.items():
            if v and (k in ('src','href','data-src','data-url','data-download','content') or k.startswith('data-')):self.links.add(v)
    def handle_data(self,d):self.text.append(d)
def canonical(u,base):
    u=html.unescape(u).replace('\\/','/').strip()
    return urllib.parse.urljoin(base,u)
def asset_kind(u):
    ext=urllib.parse.urlsplit(u).path.lower()
    if re.search(r'\.(mp4|webm|mov|m4v)$',ext):return 'video'
    if re.search(r'\.(srt|vtt|ttml|ass)$',ext):return 'caption'
    return None
def probe(url,kind):
    d={'url':url,'kind':kind}
    if not allow(url):return {**d,'status':'outside_allowlist_not_requested'}
    try:
        with open_url(url,'HEAD') as r:
            d.update(status=r.status,mime=r.headers.get('Content-Type',''),bytes=int(r.headers.get('Content-Length') or 0),final_url=r.geturl())
    except Exception as e:d['head_error']=str(e)[:160]
    try:
        with open_url(url,headers={'Range':'bytes=0-4095'}) as r:
            b=r.read(4096)
            d.update(probe_status=r.status,probe_mime=r.headers.get('Content-Type',''),probe_bytes=len(b),header_sha256=sha(b),mp4_magic=len(b)>=8 and b[4:8]==b'ftyp',webm_magic=b.startswith(b'\x1a\x45\xdf\xa3'),caption_magic=b.lstrip(b'\xef\xbb\xbf\r\n ').startswith(b'WEBVTT') or bool(re.match(rb'\s*\d+\s*\r?\n\d\d:\d\d:\d\d',b)))
            match=re.search(r'/(\d+)$',r.headers.get('Content-Range',''))
            if match:d['bytes']=int(match.group(1))
    except Exception as e:d['probe_error']=str(e)[:160]
    return d
def page(src):
    d=dict(src);d['admission']='QUARANTINE_EXTERNAL_NOT_FIT_OR_EVAL'
    try:
        with open_url(src['url']) as r:b=limited(r,LIMIT);d.update(page_status=r.status,final_url=r.geturl(),page_sha256=sha(b))
        s=b.decode('utf-8',errors='replace');p=Extract();p.feed(s)
        txt=' '.join(' '.join(p.text).casefold().split())
        # Require a resource page declaring NC-SA; never infer a license from site name.
        d['license_marker_present']=bool(re.search(r'by[-_ ]nc[-_ ]sa',s,re.I) or ('no comercial' in txt and ('compartir igual' in txt or 'compartirigual' in txt)))
        d['language_marker_present']=('lengua de señas' in txt or 'lengua de se&ntilde;as' in s.lower() or 'videolibro' in txt or 'enseñas' in txt)
        raw=p.links|{m.group(0) for m in re.finditer(r'https?:(?:\\/|/){2}[^<>"\s]+?\.(?:mp4|webm|mov|m4v|vtt|srt|ttml)(?:\?[^<>"\s]*)?',s,re.I)}
        links={}
        for u in raw:
            try:
                v=canonical(u,d['final_url']);k=asset_kind(v)
                if k and allow(v):links[v]=k
            except Exception:continue
        d['embeds_count']=len(set(p.embeds));d['track_tags']=[{**t,'src':canonical(t.get('src',''),d['final_url'])} for t in p.tracks if t.get('src')]
        d['assets']=[] if not (d['license_marker_present'] and d['language_marker_present']) else [probe(u,k) for u,k in sorted(links.items())[:8]]
    except Exception as e:d['error']=f'{type(e).__name__}: {e}'[:220]
    return d
def full_probe(row,asset):
    # One bounded video from the declared research source, only temporary local bytes.
    with tempfile.TemporaryDirectory() as td:
        path=pathlib.Path(td)/'video.mp4';url=asset['url']
        with open_url(url) as r:
            if int(r.headers.get('Content-Length') or 0)>MAX_MEDIA:raise ValueError('video over size limit')
            digest=hashlib.sha256();n=0
            with path.open('wb') as f:
                while chunk:=r.read(1024*1024):
                    n+=len(chunk)
                    if n>MAX_MEDIA:raise ValueError('video over size limit')
                    digest.update(chunk);f.write(chunk)
        cmd=['ffprobe','-v','error','-show_entries','format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,channels:stream_tags=language','-of','json',str(path)]
        info=json.loads(subprocess.check_output(cmd,timeout=45))
        return {'source':row['key'],'url':url,'bytes':n,'media_sha256':digest.hexdigest(),'ffprobe':info,'media_retained':False}
def main():
    source=json.loads((ROOT/'requests/t24_external_sources.json').read_text(encoding='utf-8'))
    with cf.ThreadPoolExecutor(max_workers=4) as ex:rows=list(ex.map(page,source['sources']))
    # Retain aggregate metadata, not media, captions, transcript or derived biometric features.
    usable=[(r,a) for r in rows for a in r.get('assets',[]) if a['kind']=='video' and a.get('mp4_magic') and 0<a.get('bytes',0)<=MAX_MEDIA]
    full=[]
    for row,asset in sorted(usable,key=lambda ra:(ra[0]['kind']!='narracion_lsa_con_voz_es',ra[1]['bytes']))[:2]:
        try:full.append(full_probe(row,asset))
        except Exception as e:full.append({'source':row['key'],'error':str(e)[:200]})
    counts=dict(requested=len(rows),pages_ok=sum('page_status' in r for r in rows),license_markers=sum(r.get('license_marker_present',False) for r in rows),language_markers=sum(r.get('language_marker_present',False) for r in rows),source_pages_with_video_header=sum(any(a.get('mp4_magic') or a.get('webm_magic') for a in r.get('assets',[])) for r in rows),caption_headers=sum(a.get('caption_magic',False) for r in rows for a in r.get('assets',[])),full_probe_success=sum('ffprobe' in r for r in full),admitted_clips=0,admitted_pairs=0)
    report=dict(schema=1,counts=counts,rows=rows,full_probe=full,scope='source acquisition feasibility only; license markers are page metadata, not a comprehensive rights adjudication; no certification of linguistic identity, reference alignment, split independence or permission for commercial use; no model training and no video/caption payloads exported.')
    (OUT/'external_source_probe.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(counts,indent=2))
    for r in rows:print(r['key'],r.get('page_status'),r.get('license_marker_present'),len(r.get('assets',[])),r.get('error',''))
if __name__=='__main__':main()
