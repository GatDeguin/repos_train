"""Post-hoc top-1 occurrence breakdown, separate from the frozen primary analysis."""
from pathlib import Path
import argparse
import collections
import hashlib
import json


def read(p):
    return json.loads(Path(p).read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--aggregate', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    aggregate = read(args.aggregate)
    assert aggregate['status'] == 'aggregated_verified_artifacts'
    result = {}
    for source in aggregate['sources']:
        root = Path(source['audit_directory'])
        manifest_path = root / 'SHA256SUMS.json'
        assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == source['manifest_sha256']
        manifest = read(manifest_path)
        def checked(name):
            path = root / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[name]
            return read(path)
        vocab = checked('vocab.json')['words']
        cohort = checked('cohort.json')
        content = set(cohort['content_indices'])
        for seed in source['seeds']:
            result[str(seed)] = {}
            for view in ('fixed48', 'physical16'):
                report = checked(f's{seed}_{view}_visual_original_dev.json')
                counts = collections.Counter()
                inside = outside = common = 0
                for row in report['rows']:
                    for prediction, reference in zip(row['top5'], row['reference_indices']):
                        first = prediction[0]
                        counts[vocab[first]] += 1
                        if first in reference:
                            inside += first in content
                            outside += first not in content
                            common += cohort['fit_document_frequency'][first] > .12 * len(cohort['fit_ids'])
                expected = aggregate['per_seed_reports'][str(seed)][view + ':visual:original']['counts']
                assert inside + outside == expected['raw_top1_hits']
                assert sum(counts.values()) == 238
                result[str(seed)][view] = {
                    'raw_top1_hits_inside_filtered_subset': inside,
                    'raw_top1_hits_outside_filtered_subset': outside,
                    'raw_top1_hits_from_terms_in_over_12_percent_of_fit': common,
                    'restricted_top1_hits_distinct_metric': expected['content_top1_hits'],
                    'first_prediction_word_counts': dict(sorted(counts.items())),
                }
    out = {
        'status': 'post_hoc_diagnostic',
        'scope': 'Descriptive token-occurrence breakdown; not a new predeclared endpoint, training rule, model selection or semantic adjudication.',
        'timing': 'Diagnostic motivated after inspecting the first two seeds; does not alter any fit or checkpoint.',
        'aggregate_sha256': hashlib.sha256(args.aggregate.read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'per_seed': result,
    }
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'output': str(args.out.resolve()), 'seeds': sorted(result)}))


if __name__ == '__main__':
    main()
