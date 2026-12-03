"""T49-C: read-only anatomical-proxy ablation of frozen T43-C-N models.

Run after T49 has populated its exact native DEV cache. No downloading,
training, checkpoint choice, captions, or coordinate export. The primary
target_homologue intervention removes only the same digit's body landmark;
same_hand_all is a broader context-removal sensitivity check.

python tools/t49c_proxy_audit.py --native t43c_frozen --parent t42_frozen \
    --cache _t49_private_cache --out audit_t49c
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile

import numpy as np

NATIVE_SOURCE_SHA256 = '9ecda09f1ad1fb5f59ea67b5d3db13ce2f6c03763e5336cb30dc5bd9d7927fdc'
BODY_OFFSET = 42
# MediaPipe Pose source order; native.window_set orders hands, body, face.
# https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/python/solutions/pose.py
BODY_DIGIT_PROXY = {
    0: BODY_OFFSET + 21, 1: BODY_OFFSET + 19, 4: BODY_OFFSET + 17,
    5: BODY_OFFSET + 22, 6: BODY_OFFSET + 20, 9: BODY_OFFSET + 18,
}
BODY_HAND_PROXIES = {0: (59, 61, 63), 1: (60, 62, 64)}
POLICIES = ('target_homologue', 'same_hand_all')


def proxy_indices(digit: int, policy: str = 'target_homologue') -> tuple[int, ...]:
    """Return only native-array BODY indices; never infer physical handedness."""
    if not 0 <= int(digit) < 10 or int(digit) != digit:
        raise ValueError('digit must be an integer in [0, 9]')
    if policy == 'target_homologue':
        return (BODY_DIGIT_PROXY[int(digit)],) if int(digit) in BODY_DIGIT_PROXY else ()
    if policy == 'same_hand_all':
        return BODY_HAND_PROXIES[int(digit) // 5]
    raise ValueError(f'unknown proxy policy: {policy}')


def mask_hidden_proxies(x, observed, digits, gap_start, gap_steps=6,
                        policy='target_homologue'):
    """Copy arrays, erase target digit + requested proxies only during its gap.

    x and observed are already the native causal window. The original arrays,
    prefix, post-gap suppression, target, scale, clock and persistence stay fixed.
    This helper is NumPy-only so its exact masking contract can be tested locally.
    """
    x = np.asarray(x)
    observed = np.asarray(observed)
    digits = np.asarray(digits)
    gap_start = np.asarray(gap_start)
    if x.ndim != 4 or x.shape[-2:] != (104, 2):
        raise ValueError('expected coordinates [windows, steps, 104, 2]')
    if observed.shape != x.shape[:-1] or observed.dtype != np.bool_:
        raise ValueError('expected boolean landmark mask')
    if digits.shape != (len(x),) or gap_start.shape != (len(x),):
        raise ValueError('digit and gap indices must match window count')
    if gap_steps != 6:
        raise ValueError('frozen T43-C-N uses six-step gaps')
    xx, mm = x.copy(), observed.copy()
    receipts = []
    for i, (digit, start) in enumerate(zip(digits, gap_start)):
        d, start = int(digit), int(start)
        if start < 2 or start + gap_steps > x.shape[1]:
            raise ValueError('invalid gap bounds')
        proxies = proxy_indices(digit, policy)
        j = 21 * (d // 5) + 1 + 4 * (d % 5)
        stop = start + gap_steps
        target = tuple(range(j, j + 4))
        if mm[i, start:stop, j:j + 4].any() or np.any(xx[i, start:stop, j:j + 4] != 0):
            raise ValueError('input did not already hide its target digit')
        if mm[i, stop:].any() or np.any(xx[i, stop:] != 0):
            raise ValueError('input exposes post-gap geometry')
        removed = int(observed[i, start:stop][:, proxies].sum()) if proxies else 0
        for index in target + proxies:
            xx[i, start:stop, index] = 0
            mm[i, start:stop, index] = False
        assert not mm[i, start:stop][:, target + proxies].any()
        assert np.all(xx[i, start:stop][:, target + proxies] == 0)
        assert np.array_equal(xx[i, :start], x[i, :start])
        assert np.array_equal(mm[i, :start], observed[i, :start])
        receipts.append({'digit': d, 'proxy_indices': list(proxies),
                         'observed_proxy_steps_removed': removed,
                         'mask_changed': not np.array_equal(mm[i], observed[i])})
    return xx, mm, receipts


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False),
                          encoding='utf-8')


def check_manifest(root):
    manifest = read(root / 'SHA256SUMS.json')
    for name, digest in manifest.items():
        if Path(name).name != name:
            raise ValueError('manifest must contain leaf filenames only')
        if sha(root / name) != digest:
            raise ValueError(f'manifest mismatch: {name}')
    return len(manifest)


def load_native_module():
    """Keep historic import-time directory creation out of previous runs."""
    file = Path(__file__).with_name('t43c_native.py')
    if sha(file) != NATIVE_SOURCE_SHA256:
        raise ValueError('native runner differs from the frozen source snapshot')
    spec = importlib.util.spec_from_file_location('t49c_frozen_native', file)
    native = importlib.util.module_from_spec(spec)
    before = Path.cwd()
    with tempfile.TemporaryDirectory(prefix='t49c_import_') as temporary:
        try:
            os.chdir(temporary)
            spec.loader.exec_module(native)
        finally:
            os.chdir(before)
    def no_acquisition(*args, **kwargs):
        raise RuntimeError('T49-C permits exact cache reuse only; acquisition disabled')
    native.source.acquire = no_acquisition
    native.source.DOWNLOADS.fetch = no_acquisition
    native.source.DOWNLOADS.get = no_acquisition
    return native


def assert_same_windows(before, archived):
    if len(before) != len(archived):
        raise ValueError('native window count changed')
    for current, expected in zip(before, archived):
        for key in expected:
            if isinstance(expected[key], float):
                if not np.isclose(current[key], expected[key], rtol=1e-6, atol=1e-7):
                    raise ValueError(f'window field changed: {key}')
            elif current[key] != expected[key]:
                raise ValueError(f'window identity/selection changed: {key}')


def summarize(values, rows, baseline=None):
    values = np.asarray(values, dtype=np.float64)
    episodes = sorted({r['episode'] for r in rows})
    by_episode = {}
    for episode in episodes:
        ix = np.array([r['episode'] == episode for r in rows])
        by_episode[episode] = {'windows': int(ix.sum()), 'mae': float(values[ix].mean())}
    by_digit = {}
    for digit in range(10):
        ix = np.array([r['digit'] == digit for r in rows])
        by_digit[str(digit)] = {'windows': int(ix.sum()), 'mae': float(values[ix].mean())}
    out = {'mae': float(values.mean()),
           'macro_recording_mae': float(np.mean([v['mae'] for v in by_episode.values()])),
           'by_recording': by_episode, 'by_digit': by_digit}
    if baseline is not None:
        delta = values - np.asarray(baseline, dtype=np.float64)
        out['delta_mae_vs_before'] = float(delta.mean())
        out['windows_worse_vs_before'] = int((delta > 1e-8).sum())
        out['windows_better_vs_before'] = int((delta < -1e-8).sum())
        out['windows_unchanged_vs_before'] = int((np.abs(delta) <= 1e-8).sum())
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, default=Path('t43c_frozen'))
    parser.add_argument('--parent', type=Path, default=Path('t42_frozen'))
    parser.add_argument('--cache', type=Path, default=Path('_t49_private_cache'))
    parser.add_argument('--out', type=Path, default=Path('audit_t49c'))
    args = parser.parse_args(argv)
    native_dir, parent, cache, out = [p.resolve() for p in (args.native, args.parent, args.cache, args.out)]
    for root in (native_dir, parent, cache):
        if out == root or root in out.parents:
            raise ValueError('audit output cannot modify an input directory')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('audit output must be empty; preserve previous before/after evidence')
    out.mkdir(parents=True, exist_ok=True)
    native_manifest_files = check_manifest(native_dir)
    parent_manifest = read(parent / 'SHA256SUMS.json')
    for name in ('frozen.json', 'protocol.json', 'dev_acquisition.json'):
        if sha(parent / name) != parent_manifest[name]:
            raise ValueError(f'T42 lineage mismatch: {name}')
    frozen = read(native_dir / 'frozen.json')
    protocol = read(native_dir / 'protocol.json')
    if sha(native_dir / 'protocol.json') != frozen['protocol_sha256']:
        raise ValueError('native frozen protocol mismatch')
    if sha(parent / 'frozen.json') != protocol['parent_frozen_sha256']:
        raise ValueError('native/T42 parent mismatch')
    admitted = {r['id']: r for r in read(parent / 'dev_acquisition.json') if r['status'] == 'admitted'}
    native_receipts = {r['id']: r for r in read(native_dir / 'dev_acquisition.json') if r['status'] == 'admitted'}
    if len(admitted) != 238 or set(admitted) != set(native_receipts):
        raise ValueError('expected exactly the frozen 238 native DEV clips')
    for cid, receipt in admitted.items():
        old = native_receipts[cid]
        for key in ('sha256', 'cache_sha256', 'episode', 'split'):
            if receipt[key] != old[key]:
                raise ValueError(f'source/cache receipt mismatch: {key}')
        if receipt['split'] != 'dev':
            raise ValueError('only historical DEV is allowed')
        file = cache / (receipt['sha256'] + '.npz')
        if not file.is_file() or sha(file) != receipt['cache_sha256']:
            raise ValueError(f'missing or changed frozen native cache for {cid}; no download attempted')
    c = load_native_module()
    import torch
    from safetensors.torch import load_file
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    c.P = out
    c.PRE = parent
    c.source.CACHE = cache
    c.source.OUT = out
    q, rows = c.window_set(admitted, 'dev_before')
    assert_same_windows(rows, read(native_dir / 'dev_windows.json')['rows'])
    if len(rows) != 826:
        raise ValueError('expected frozen 826-window DEV cohort')
    coordinates, observed = q[0].numpy(), q[1].numpy()
    digits = q[2].argmax(1).numpy()
    starts = q[-1].numpy()
    variants = {'before': q}
    changes = {}
    for policy in POLICIES:
        x, m, receipts = mask_hidden_proxies(coordinates, observed, digits, starts, c.G, policy)
        variants[policy] = (torch.from_numpy(x), torch.from_numpy(m), *q[2:])
        changes[policy] = {'windows_with_proxy_channel': sum(bool(r['proxy_indices']) for r in receipts),
                           'windows_mask_changed': sum(r['mask_changed'] for r in receipts),
                           'observed_proxy_steps_removed': sum(r['observed_proxy_steps_removed'] for r in receipts),
                           'per_window': receipts}
    np.testing.assert_array_equal(q[0].numpy(), coordinates)
    np.testing.assert_array_equal(q[1].numpy(), observed)
    archived = read(native_dir / 'report.json')
    details, metrics = {}, {}
    persistence = c.errors(q[-3], q)[0].numpy().astype(np.float64)
    np.testing.assert_allclose(persistence, archived['window_errors']['persistence']['mae'], atol=2e-6, rtol=1e-6)
    max_drift = 0.
    for seed in protocol['seeds']:
        for mode in ('relation', 'raw', 'nuisance'):
            model_key = f'{seed}_{mode}'
            weights = native_dir / (model_key + '.safetensors')
            if sha(weights) != frozen['models'][model_key]['sha256']:
                raise ValueError('native checkpoint hash changed')
            net = c.Net().eval()
            net.load_state_dict(load_file(str(weights)), strict=True)
            expected = np.array(archived['window_errors'][model_key + '_original']['mae'])
            before = None
            for policy, variant in variants.items():
                prediction = c.predict(net, variant, mode, 'original')
                errors, rmse = c.errors(prediction, q)
                values = errors.numpy().astype(np.float64)
                if policy == 'before':
                    max_drift = max(max_drift, float(np.max(np.abs(values - expected))))
                    np.testing.assert_allclose(values, expected, atol=1e-5, rtol=1e-5,
                                               err_msg='before inference no longer matches archived native errors')
                    before = values
                key = model_key + '_' + policy
                details[key] = {'mae': values.tolist(), 'rmse': rmse.numpy().astype(np.float64).tolist()}
                metrics[key] = summarize(values, rows, before)
                print('T49C_INFERENCE', key, metrics[key]['mae'], flush=True)
    aggregated = {}
    for mode in ('relation', 'raw', 'nuisance'):
        before = np.mean([details[f'{s}_{mode}_before']['mae'] for s in protocol['seeds']], axis=0)
        for policy in variants:
            values = np.mean([details[f'{s}_{mode}_{policy}']['mae'] for s in protocol['seeds']], axis=0)
            aggregated[f'{mode}_{policy}'] = summarize(values, rows, before)
    contrasts = {}
    for policy in variants:
        relation = np.mean([details[f'{s}_relation_{policy}']['mae'] for s in protocol['seeds']], axis=0)
        contrasts[policy] = {}
        for comparator in ('raw', 'nuisance', 'persistence'):
            base = persistence if comparator == 'persistence' else np.mean([details[f'{s}_{comparator}_{policy}']['mae'] for s in protocol['seeds']], axis=0)
            gain = base - relation
            groups = {'all': np.ones(len(rows), dtype=bool),
                      'target_with_body_homologue': np.isin(digits, list(BODY_DIGIT_PROXY)),
                      'middle_and_ring_no_body_homologue': ~np.isin(digits, list(BODY_DIGIT_PROXY))}
            contrasts[policy][comparator] = {name: {'windows': int(ix.sum()),
                'comparator_minus_relation_mae': float(gain[ix].mean()),
                'relation_mae': float(relation[ix].mean()), 'comparator_mae': float(base[ix].mean())}
                for name, ix in groups.items()}
    no_proxy = ~np.isin(digits, list(BODY_DIGIT_PROXY))
    for seed in protocol['seeds']:
        for mode in ('relation', 'raw', 'nuisance'):
            a = np.asarray(details[f'{seed}_{mode}_before']['mae'])[no_proxy]
            b = np.asarray(details[f'{seed}_{mode}_target_homologue']['mae'])[no_proxy]
            if not np.array_equal(a, b):
                raise ValueError('target_homologue changed the middle/ring negative control')
    audit_protocol = {'scope': 'Frozen T43-C-N checkpoint sensitivity on reused historical DEV only; artificial finger gaps. No retraining, semantic claim, real-occlusion claim, or TEST.',
        'primary_intervention': 'target_homologue', 'secondary_intervention': 'same_hand_all',
        'mapping': {str(k): v for k, v in BODY_DIGIT_PROXY.items()},
        'same_hand_mapping': {str(k): list(v) for k, v in BODY_HAND_PROXIES.items()},
        'mapping_source': 'https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/python/solutions/pose.py',
        'mask_rule': 'Coordinates zero and visibility false only during the six-step gap; same altered inputs for relation/raw/nuisance. Prefix, hidden target, wrist, scale, elapsed clock, persistence, window identities, weights stay fixed.',
        'interpretation': 'A drop establishes checkpoint sensitivity to removing these channels under a mask-distribution shift. same_hand_all also removes legitimate other-digit context; neither drop alone measures target leakage or semantic usefulness.',
        'selection': 'All nine original frozen checkpoints and both declared ablations; no performance-based choice.',
        'native_source_sha256': sha(Path(__file__).with_name('t43c_native.py')),
        'audit_source_sha256': sha(Path(__file__)), 'native_protocol_sha256': sha(native_dir/'protocol.json'),
        'native_frozen_sha256': sha(native_dir/'frozen.json'), 't42_frozen_sha256': sha(parent/'frozen.json'),
        'cache_source_receipts_sha256': sha(parent/'dev_acquisition.json'),
        'seeds': protocol['seeds'], 'native_manifest_files_verified': native_manifest_files,
        'cache_files_verified': len(admitted), 'no_network': True, 'test_opened': False,
        'exports': 'Hashes, original and ablated errors, aggregates, window identifiers and mask removal counts only; no coordinates or captions.'}
    dump(out/'protocol.json', audit_protocol)
    dump(out/'mask_audit.json', changes)
    dump(out/'report.json', {'scope': audit_protocol['scope'], 'metrics': metrics,
        'aggregated': aggregated, 'contrasts': contrasts, 'window_errors': details,
        'persistence': summarize(persistence, rows),
        'verification': {'before_reinferred_values': 9*826*6*8,
                         'before_max_archived_mae_difference': max_drift,
                         'unaffected_middle_ring_windows': int(no_proxy.sum()),
                         'unaffected_middle_ring_exact': True, 'test_opened': False}})
    dump(out/'SHA256SUMS.json', {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'SHA256SUMS.json'})
    print('T49C_COMPLETE', len(rows), max_drift, flush=True)


if __name__ == '__main__':
    main()
