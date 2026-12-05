"""Align published Spanish narration to booklet turns before any visual predictions.
Uses only private input files containing native Spanish and page images/OCR.
Source spans index the privately saved ordered-line extraction of the UNICEF PDF.
"""
from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher
import hashlib,json,re,unicodedata,sys

P=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
pages={
14:((109,134),[(75,75),(76,76),(77,80),(81,82)]),
16:((135,163),[(84,84),(85,85),(86,88),(89,90)]),
18:((168,199),[(92,93),(94,95),(96,102),(103,103),(104,105)]),
20:((201,248),[(107,107),(108,108),(109,110),(111,112),(113,115),(116,117),(118,119),(120,122),(123,124),(125,126),(127,128)]),
24:((265,309),[(132,132),(133,133),(134,134),(135,136),(137,138),(139,139),(140,140)])}

def norm(s):
    t=unicodedata.normalize('NFD',s.lower());t=''.join(c for c in t if not unicodedata.combining(c))
    return re.findall(r'[a-z0-9]+',t)

def dump(path,data):
    b=(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True)+'\n').encode('utf8');path.write_bytes(b);return hashlib.sha256(b).hexdigest()

def load_json(name):
    return json.loads((P/name).read_text())

doc={r['line']:r['text'] for r in load_json('publisher_pdf_lines_private.json')}
words=load_json('words_private.json')
manifest=[];audit=[]
for page,((pstart,pend),spans) in pages.items():
    audio=[r for r in words if pstart<=.5*(r['start']+r['end'])<pend]
    atoks=[norm(r['word'])[0] for r in audio]
    ocr=Counter(norm((P/f'page_{page}_ocr_private.txt').read_text()))
    turns=[]
    for a,b in spans:
        s=' '.join(doc[i] for i in range(a,b+1)).strip('— ')
        s=re.sub(r'(\.)24$','.',s)
        turns.append(s)
    wt=[w for s in turns for w in norm(s)]
    match=SequenceMatcher(None,wt,atoks,autojunk=False)
    amap={b.a+j:b.b+j for b in match.get_matching_blocks() for j in range(b.size)}
    offset=0
    local=[]
    for i,s in enumerate(turns,1):
        units=norm(s);n=len(units)
        mapped=[(j,amap[j+offset]) for j in range(n) if j+offset in amap];offset+=n
        st=audio[mapped[0][1]]['start'] if mapped else None
        en=audio[mapped[-1][1]]['end'] if mapped else None
        ocr_n=sum((ocr & Counter(units)).values())
        reasons=[]
        if n<3 or len(mapped)<3 or len(mapped)/n<.65:reasons.append('audio_support')
        if not mapped or mapped[0][0]>1 or mapped[-1][0]<n-2:reasons.append('unanchored_endpoint')
        if en is None or en-st<1.2 or en-st>30:reasons.append('duration')
        if ocr_n/n<.65:reasons.append('page_support')
        uid=f'p{page:02d}-u{i:02d}'
        audit.append(dict(id=uid,words_pdf=n,words_aligned=len(mapped),words_page=ocr_n,reasons=reasons))
        if not reasons:
            local.append(dict(id=uid,group=f'p{page:02d}',start=round(max(pstart,st-.25),3),end=round(min(pend,en+.25),3),text=s,source='UNICEF/Pablo Bernasconi, printed Spanish; Vosk timed editorial narration and displayed page OCR',raw_start=st,raw_end=en,words=n,matched_ocr=ocr_n,matched_audio=len(mapped)))
    for a,b in zip(local,local[1:]):
        if a['end']>b['start']:
            midpoint=round((a['raw_end']+b['raw_start'])/2,3)
            a['end']=midpoint;b['start']=midpoint
    manifest.extend(local)
assert all(105<=x['start']<x['end']<=310 for x in manifest)
assert all(a['end']<=b['start'] for a,b in zip(manifest,manifest[1:]))
sha=dump(P/'units_private.json',manifest)
rows,dropped=len(audit),Counter(r for q in audit for r in q['reasons'])
inputs=['publisher_pdf_lines_private.json','words_private.json','spanish.traineddata']+[f'page_{k}_ocr_private.txt' for k in pages]
agg=dict(scope='Spanish reference alignment for external development; 1 work, 1 credited LSA reader; no independent LSA-to-text timing or factual adjudication; no model scores used',
    source_sha256='a3479c14ececf52458929a0d79860e0d30056b79751076d35dc6a35b108ddc1d',
    readout='5 displayed story spreads. Turns derived from dialogue punctuation or individual listed food items on p20; greetings without ≥3 exact matches excluded. Fourier/audio features never provided to visual models.',
    audio_model=dict(name='vosk-model-small-es-0.42',release_zip_sha256='09b239888f633ef2f0b4e09736e3d9936acfd810bc65d53fad45261762c6511f',asr_all_words=len(words)),
    units_considered=rows,units_admitted=len(manifest),groups=5,by_group=dict(Counter(x['group'] for x in manifest)),
    word_tokens=sum(x['words'] for x in manifest),matched_audio=sum(x['matched_audio'] for x in manifest),matched_page_ocr=sum(x['matched_ocr'] for x in manifest),
    omitted_reasons_nonexclusive=dict(dropped),window_s=sum(x['end']-x['start'] for x in manifest),manifest_sha256=sha,
    visual_segmentation={k:list(v[0]) for k,v in pages.items()},private_input_sha256={k:hashlib.sha256((P/k).read_bytes()).hexdigest() for k in inputs},
    reference_sha256_semantics='Each full private reference encoded as stored in UTF8. No text, images, media or voices in public receipt.')
dump(P/'admission_audit_private.json',audit);dump(P/'reference_aggregate.json',agg)
print(json.dumps({k:v for k,v in agg.items() if k in ('units_considered','units_admitted','by_group','word_tokens','matched_audio','matched_page_ocr','manifest_sha256','window_s','omitted_reasons_nonexclusive')},sort_keys=True))
