"""Verifica huellas, recuentos del panel histórico y procedencia de cada entrada sin leer videos."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from evaluar import FILES, digest


def main(history, prev, matches, measured):
    report = json.loads(measured.read_text())
    weights = {}
    for name in FILES:
        path = (history if (history/name).exists() else prev)/name
        assert digest(path)==FILES[name]
        with zipfile.ZipFile(path) as z:
            for member in z.namelist():
                if member.endswith('.safetensors') or member in ('lsa_v63_study/candidate.npz',
                                                                 'LSA64_V6_2/weights/camera_adapted_svm.npz'):
                    weights[member] = hashlib.sha256(z.read(member)).hexdigest()
            if 't2_study/fresh_eval_12.json' in z.namelist():
                results = json.loads(z.read('t2_study/fresh_eval_12.json'))
                rows = results['predictions']
                assert len(rows)==len({r['id'] for r in rows})==256
                recounted = {}
                for model in ('stable','previous','T1'):
                    counted = {'top_k':{str(k):sum(r['expected'] in r[model][:k] for r in rows) for k in (1,3,5)},
                               'emitidos':sum(bool(r[model]) for r in rows)}
                    saved = results['metrics'][model]['all']
                    assert counted['top_k']['1']==saved['top1_count']
                    assert counted['top_k']['3']==256*saved['top3']
                    assert counted['top_k']['5']==256*saved['top5']
                    assert counted['emitidos']==256-saved['abstentions']
                    recounted[model] = counted
    entries = report['fuentes']['handup_historico']['entradas']
    existing = json.loads(matches.read_text())
    files = {}
    for r in existing:
        if r['id'] not in entries:
            continue
        assert r['sha256']==entries[r['id']]['sha256_video']
        files[r['id']]=r['historical_file']
    assert len(files)==10 and all(v.endswith('_001_001.mp4') for v in files.values())
    return {'historico_256_recuento_desde_rankings':recounted,'huellas_pesos_archivos_originales':weights,
            'cotejo_de_diez_videos_handup_con_lsa64':files, 'fuente_cotejo_sha256':digest(matches)}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for tag in ('research','base','matches','medido','out'):
        p.add_argument(tag,type=Path)
    a=p.parse_args()
    a.out.write_text(json.dumps(main(a.research,a.base,a.matches,a.medido),ensure_ascii=False,indent=2)+'\n')
