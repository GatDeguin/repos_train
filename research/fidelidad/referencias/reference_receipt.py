"""Generate a public aggregate and per-unit hash receipt without distributing book text or media."""
import json,hashlib,re,unicodedata,sys
from pathlib import Path
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
source=root/'units_private.json'
expected='11bdb30bc3dbc2fe36f9ee3e0d26dfdc6fd0062dd5a040b0c8e05f0c66c61328'
d=lambda b:hashlib.sha256(b).hexdigest()
assert d(source.read_bytes())==expected
units=[]
for q in json.loads(source.read_text()):
    norm=' '.join(re.findall(r'[a-z0-9]+',''.join(c for c in unicodedata.normalize('NFD',q['text'].lower()) if not unicodedata.combining(c))))
    item={k:q[k] for k in ('id','group','start','end','words','matched_audio','matched_ocr')}
    item['normalized_reference_sha256']=d(norm.encode())
    item['reference_utf8_sha256']=d(q['text'].encode())
    units.append(item)
out={'private_manifest_sha256':expected,'video_sha256':'a3479c14ececf52458929a0d79860e0d30056b79751076d35dc6a35b108ddc1d',
    'video_publisher':'https://www.educ.ar/recursos/155191/bernasconi-videolibro-lsa','book_publisher':'https://www.unicef.org/lac/crianza/seguridad-proteccion/cuentos-que-cuidan',
    'time_unit':'seconds since start of original 1920x1080 30fps container','periods_are':'Intervals derived from Spanish speech aligned against print; sign-to-Spanish timing has no independent adjudication.',
    'reference_normalization':'NFD, lowercase, strip combining marks, match [a-z0-9]+ and join with a single space.',
    'factual_inventory_prior_to_model_output':{'cardinals_gt_one':{'p20-u05':'2; hamburguesas','p24-u04':'20; metros recorridos'},'negative_surface':{'p18-u03':'negación categórica, enfermedad','p18-u05':'interrogativa negativa, casco disponible','p24-u02':'predicción negativa, distancia alcanzable por el interlocutor'}},
    'units':units}
(root/'public_reference_bank.json').write_text(json.dumps(out,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
