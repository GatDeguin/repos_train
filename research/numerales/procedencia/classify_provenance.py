"""Manual observations at three decoded quantiles per paired video, joined to numeric evidence."""
from pathlib import Path
import json
import sys
from collections import Counter
root=Path(sys.argv[1]); report=json.loads((root/'metrics.json').read_text())
gloves={'087','150','255','548','549','551','558','561','034','147','251','285','294','445','547','550','557','559'}
panels={'171','175','178','246','166','464'}
for p in report['pairs']:
    k=p['id'].rsplit('_',1)[-1]
    p['visual_scope']='simultaneous_three_panes' if k in panels else ('colored_gloves' if k in gloves else 'single_view_ungloved')
    p['pair_same_take_visual']=False
    p['publisher_source']='LSA Database (broad; publisher identifies reuse of LSA64 in part of collection)'
    p['historical_independence']='possible LSA64 reuse; exclude from unseen-history claims' if k in gloves else 'unverified'
report['visual_criteria']='Three simultaneous depictions count as multipanel, whether or not the person in multiple panels is the same. Colored pink/green gloves and characteristic clothing/background flag possible LSA64 reuse, not an identity match. Historical lexical overlap and signer identity not ruled out by distinct composition.'
report['sources']=['https://github.com/Avril2304/HandUp/blob/f6baaae16df94e8a58b0efeef378de09ac221ce3/README.md','https://github.com/Avril2304/HandUp/blob/f6baaae16df94e8a58b0efeef378de09ac221ce3/ProyectoFinal/signs_database.json','https://www.cedeti.cl/recursos-gratuitos/tecnologias-inclusivas/suenaletras/','https://facundoq.github.io/datasets/lsa64/']
report['counts']={split:dict(Counter(p['visual_scope'] for p in report['pairs'] if p['split']==split)) for split in ('alignment','development')}
report['archive_metadata_checks']={}
cut=root/'matches_cut.json'
if cut.exists():
    hits=json.loads(cut.read_text())
    for p in report['pairs']:
        names=hits.get(p['id'],[])
        if names:
            p['historical_independence']='matched official LSA64 CUT by CRC-32 and member length'
            p['official_members']=names
        elif p['visual_scope']=='colored_gloves':
            p['historical_independence']='unverified'
sha_file=root/'sha256_cut_matches.json'
if sha_file.exists():
    strong={r['id']:r for r in json.loads(sha_file.read_text())}
    for p in report['pairs']:
        if p['id'] in strong:
            assert strong[p['id']]['sha256']==p['digest_b']
            p['historical_independence']='byte-identical SHA-256 in official LSA64 CUT'
report['byte_unique_open_files']=len({p[k] for p in report['pairs'] for k in ('digest_a','digest_b')})
for name in ['raw','cut']:
    f=root/f'matches_{name}.json'
    if f.exists():
        j=json.loads(f.read_text());report['archive_metadata_checks'][name]={'number_of_entries':3200,'matches_crc32_and_size':{k:v for k,v in j.items() if v},'opened_historical_media':0}
(root/'decision.json').write_text(json.dumps(report,indent=2))
print(report['counts']); print(report['archive_metadata_checks'])
