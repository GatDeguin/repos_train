"""Paired text-only audit against the frozen T116 output vocabulary."""
import argparse
import csv
import hashlib
import itertools
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
import numpy as np
from objetivo_literal import codifica,decodifica,normaliza

root=Path(__file__).resolve().parent

def run(project,weights):
    sys.path[:0]=[str(project/'research'),str(project/'tools')]
    import t116_causal_relational as t
    with np.load(weights,allow_pickle=False) as d:
        vocabulary=[tuple(v) for v in json.loads(d['vocab_json'].item())]
    lemma=defaultdict(dict)
    with (root/'pares_fuente.csv').open(encoding='utf-8') as f:
        for r in csv.DictReader(f):lemma[r['lema']][r['numero']]=r['rotulo_anexo']
    attested=json.loads((root/'cn_rows.json').read_text())
    contrasts={
       'siete_sustantivos_del_anexo_sin_articulos':[(p['singular'],p['plural']) for p in lemma.values()],
       'cuatro_ocurrencias_atestiguadas_sin_determinantes':[
           (r['sg'].removeprefix('una ').removeprefix('la '),r['pl'].removeprefix('las ')) for r in attested],
       'pares_numeros_en_letras_1_a_10':list(itertools.combinations('uno dos tres cuatro cinco seis siete ocho nueve diez'.split(),2)),
       'pares_numeros_en_digitos_1_a_10':list(itertools.combinations([str(i) for i in range(1,11)],2)),
       'formas_y_construcciones_de_control':[
           ('ver','volver'),('medicina','médico'),('informar','información'),('variante','variantes'),
           ('mes','mesa'),('la persona vio a la médica','la médica vio a la persona'),('no viene','viene'),
           ('¿viene?','viene'),('si','sí'),('mi tarjeta','tu tarjeta')],
    }
    seen=set()
    checks={}
    for name,pairs in contrasts.items():
        stable=[]
        proposed=[]
        for a,b in pairs:
            ref=t.prev.targets([{'text':a},{'text':b}],vocabulary)
            stable.append(bool(np.any(ref[0]!=ref[1])))
            proposed.append(codifica(a)!=codifica(b))
            seen.update([a,b])
        checks[name]={'total':len(pairs),'distinguidos_T116':sum(stable),'distinguidos_bytes_ordenados':sum(proposed)}
    invariants=0
    for s in seen:
        seq=codifica(s)
        for variant in (s.upper(),unicodedata.normalize('NFD',s),'  '+s.replace(' ','   ')+'\t'):
            assert codifica(variant)==seq
            invariants+=1
        assert decodifica(seq)==normaliza(s)
    assert all(v['total']==v['distinguidos_bytes_ordenados'] for v in checks.values())
    invalid=0
    for seq in [(0,), (1, 1, 2), (1,259,2), (1, 198, 2)]:
        try: decodifica(seq)
        except (ValueError,UnicodeError): invalid+=1
        else: raise AssertionError(seq)
    return {'tarea':'sensibilidad de una representación del español; sin aprendizaje ni video',
            'alphabet_size':259,'checkpoints_fit':0,'images_opened':0,'source_annotation_lexical_pairs':7,
            'lexical_test_opened_for_visual_evaluation':False,'tables':checks,
            'text_normalization_invariance_checks':invariants,'unique_strings_roundtripped':len(seen),
            'malformed_sequences_rejected':invalid,'numero_palabra_y_digito_equivalentes_por_el_codec':False,
            'corpus_target_fingerprint_sha256':hashlib.sha256(json.dumps([(s,codifica(s)) for s in sorted(seen)],ensure_ascii=False,separators=(',',':')).encode()).hexdigest(),
            'private_checkpoint_sha256':hashlib.sha256(weights.read_bytes()).hexdigest()}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['project','weights','out']:p.add_argument(k,type=Path)
    a=p.parse_args();res=run(a.project,a.weights)
    a.out.write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')
    print(res['tables'])
