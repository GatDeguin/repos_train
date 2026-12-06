"""Abstención para dos buscadores por plantilla congelados. Separa el ajuste y la evaluación."""
import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np

from evaluate import one_distance, session, sig
from score import distances, observation

WEIGHTS_SHA = '59f47f5dc7ffc02f00df6b0563bead2eca0de15b4bd96851b0c690ab8f58e805'
PROTOCOL = Path(__file__).with_name('protocolo.md')
MODES = {'original': 'real', 'static': 'static', 'shuffle': 'shuffled', 'reverse': 'reversed',
         'blank': 'blank', 'mask_only': 'mask_only'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_side(base, split, side, rows, keys):
    data = {}
    for row in rows:
        label = row['id']
        with np.load(base / split / side / (label + '.npz'), allow_pickle=False) as f:
            if str(f['sha256']) != row[side + '_sha256']:
                raise ValueError(f"Fuente discordante para {split}/{side}/{label}")
            data[label] = {k: f[k] for k in keys}
    return data


def build(method, rows, args, split, modes):
    if method == 'SLI':
        model, _, hidden = session(args.weights)
        def vector(v, key, mode):
            return sig(v, mode, model, hidden, key)[0]
        def distance(a, b):
            return one_distance(a, b, (0., 0., 1.))
        source, keys = args.sli_pose, ('sf', 'contact')
    else:
        def vector(v, key, mode):
            return observation(v, MODES[mode])
        def distance(a, b):
            return distances(a, b, 'sequence_dtw')
        source, keys = args.dtw_pose, ('coords', 'hw')
    raw_refs = read_side(source, split, 'A', rows, keys)
    refs = {k: vector(v, k, 'original') for k, v in raw_refs.items()}
    queries = read_side(source, split, 'B', rows, keys)
    result = {}
    for mode in modes:
        records = []
        for row in rows:
            name = row['id']
            begin = time.perf_counter()
            q = vector(queries[name], name, mode)
            ds = [] if q is None else [(distance(r, q), j) for j, r in refs.items() if r is not None]
            ranked = sorted((d, j) for d, j in ds if np.isfinite(d))
            absent = [(d, j) for d, j in ranked if j != name]
            records.append({
                'label': row['label'], 'id': name, 'stratum': row['presentation'],
                'known': summarize(ranked, name), 'absent': summarize(absent, name),
                'seconds': time.perf_counter() - begin
            })
        result[mode] = records
    return result


def summarize(neighbours, key):
    ids = [name for _, name in neighbours]
    if len(ids) >= 2:
        d1, d2 = neighbours[0][0], neighbours[1][0]
        margin = (d2 - d1) / max(d2, 1e-12)
    else:
        margin = None
    return {'best': ids[0] if ids else None, 'rank': 1 + ids.index(key) if key in ids else None,
            'margin': margin}


def accepted(report, threshold):
    if threshold is None:
        return report['best'] is not None
    return report['margin'] is not None and report['margin'] >= threshold


def outcome(row, threshold):
    emit = accepted(row['known'], threshold)
    wrong = accepted(row['absent'], threshold)
    return emit, int(emit and row['known']['rank'] == 1), int(wrong)


def select(rows):
    values = sorted({r[s]['margin'] for r in rows for s in ('known', 'absent')
                     if r[s]['margin'] is not None})
    if not values:
        raise ValueError("Calibración sin distancias válidas")
    proposals = [0., *((a+b)/2 for a, b in zip(values, values[1:])), np.nextafter(values[-1], np.inf)]
    def objective(th):
        evaluated = [outcome(r, th) for r in rows]
        false_accepts = sum(y[2] for y in evaluated)
        correct = sum(y[1] for y in evaluated)
        return correct + len(rows) - false_accepts, -false_accepts, th
    return float(max(proposals, key=objective))


def ratio(a, b):
    return a / b if b else None


def summary(rows, th, detail=False):
    n = len(rows)
    states = [outcome(r, th) for r in rows]
    emit = sum(a for a, _, _ in states)
    hit = sum(b for _, b, _ in states)
    false = sum(c for _, _, c in states)
    by = {}
    top = {}
    for k in (1, 3, 5):
        top[str(k)] = sum(int(e and r['known']['rank'] is not None and r['known']['rank'] <= k)
                          for (e, _, _), r in zip(states, rows))
    f1 = []
    for r, (e, h, w) in zip(rows, states):
        count = sum(y[0] and x['known']['best'] == r['id'] for x, y in zip(rows, states))
        f1.append(2*h/(1+count))
        if detail:
            by[r['label']] = {'estrato': r['stratum'], 'acepta_presente': bool(e),
                              'acierto_presente': h, 'acepta_ausente': w}
    return {'consultas': n, 'presente': {'emisiones': emit, 'abstenciones': n-emit,
            'cobertura': ratio(emit, n), 'aciertos': hit, 'exactitud_total': ratio(hit, n),
            'precision_condicional': ratio(hit, emit), 'top_k_aciertos': top,
            'macro_f1': float(np.mean(f1))},
            'ausente': {'falsas_aceptaciones': false, 'fraccion_falsas_aceptaciones': ratio(false, n),
            'abstenciones_correctas': n-false}, 'decisiones_correctas_dos_escenarios': hit+n-false,
            'decisiones_totales': 2*n, **({'por_clase': by} if detail else {})}


def evaluate_modes(modes, th):
    results = {}
    for mode, rows in modes.items():
        timed = np.array([r['seconds']*1000 for r in rows])
        info = {'siempre_emitir_si_hay_geometria': summary(rows, None),
                'calibrado': summary(rows, th, detail=mode=='original'),
                'latencia_consulta_ms': {'mediana': float(np.median(timed)),
                                         'p95': float(np.quantile(timed,.95))}}
        if mode == 'original':
            for kind in sorted({r['stratum'] for r in rows}):
                subset = [r for r in rows if r['stratum'] == kind]
                info[kind] = { 'siempre_emitir': summary(subset, None), 'calibrado': summary(subset, th)}
            delta = []
            for r in rows:
                a = outcome(r, th)
                b = outcome(r, None)
                delta.append((a[1]-a[2])-(b[1]-b[2]))
            info['cambio_pareado_aciertos_dos_escenarios_por_consulta'] = {
                'mejor': sum(x > 0 for x in delta), 'igual': sum(x == 0 for x in delta),
                'peor': sum(x < 0 for x in delta)}
        results[mode] = info
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['ajustar','evaluar'])
    for name in ('manifest','weights','sli_pose','dtw_pose','thresholds','out'):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    if sha(args.weights) != WEIGHTS_SHA:
        raise ValueError('SHA-256 inesperado de SLI')
    rows = json.loads(args.manifest.read_text())
    split = 'alignment' if args.action == 'ajustar' else 'development'
    selected = [r for r in rows if r['split']==split and r['presentation']!='simultaneous_three_panes']
    if len({r['id'] for r in selected}) != {'alignment': 16, 'development': 14}[split]:
        raise ValueError('Partición inesperada')
    if {r['id'] for r in rows if r['split']=='alignment'} & {r['id'] for r in rows if r['split']=='development'}:
        raise ValueError('Conceptos superpuestos')
    config = {'modelo_sli_sha256': WEIGHTS_SHA, 'protocolo_sha256': sha(PROTOCOL),
              'manifiesto_abierto_sha256': sha(args.manifest),
              'evaluador_sha256': sha(Path(__file__))}
    if args.action == 'ajustar':
        if args.thresholds.exists():
            raise FileExistsError(f'Ya hay un umbral en {args.thresholds}')
        thresholds = {}
    else:
        lock = json.loads(args.thresholds.read_text())
        if lock['config'] != config: raise ValueError('Configuración distinta a la del ajuste')
        thresholds = lock['umbrales']
    evaluated = {}
    for method in ('SLI','DTW'):
        modes = build(method, selected, args, split, ['original'] if split == 'alignment' else MODES)
        if split == 'alignment':
            thresholds[method] = select(modes['original'])
        evaluated[method] = evaluate_modes(modes, thresholds[method])
    if split == 'alignment':
        args.thresholds.write_text(json.dumps({'config': config, 'umbrales': thresholds}, indent=2)+'\n')
    report = {'particion': split, 'umbrales': thresholds, 'constancia_umbral_sha256': sha(args.thresholds),
              'resultados': evaluated, 'rss_max_kib_linux': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')

if __name__ == '__main__':
    main()
