"""Verify published aggregates without access to medical images, weights or accelerators."""
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
def load(name):
    return json.loads((ROOT / 'results' / (name + '.json')).read_text())

def validate():
    results = load('aggregate')
    reference = load('archive')
    report = load('verification')
    assert len({(r['group'], r['method'], r['stage'], r['dataset']) for r in results}) == len(results)
    assert set(reference['vectors']) == set('DCOF')
    for setting, records in reference['vectors'].items():
        assert len(records) == 5
        center = list(map(mean, zip(*records)))
        distance = [math.sqrt(mean((x - y) ** 2 for x, y in zip(row, center))) for row in records]
        seed = distance.index(min(distance)) + 1
        assert seed == reference['seeds'][setting] == report['seeds'][setting]
        group = [r for r in results if r['group'] == setting]
        assert all(r['seed'] == seed and r['passed'] for r in group)
        assert all(abs(r['score'] - r['archive']) <= r['max_error_pp'] + 1e-10 for r in group)
        assert max(r['max_error_pp'] for r in group) < (1e-5 if setting == 'F' else 1e-7)
        print(setting, 'seed', seed, 'comparisons', len(group))
    for key in [*'DCOF', 'all']:
        rows = [r for r in results if key == 'all' or key == r['group']]
        total = report if key == 'all' else report['settings'][key]
        assert len(rows) == total['comparisons']
        assert len({(r['group'],r['method'],r['stage']) for r in rows}) == total['stages']
        assert sum(r['slices'] for r in rows) == total['slice_predictions']
        assert sum(r['cases'] for r in rows) == total['case_predictions']
        assert max(r['max_error_pp'] for r in rows) == total['max_abs_difference_pp']
    print('Checked', report['comparisons'], 'comparisons and', report['slice_predictions'], 'slice predictions.')

if __name__ == '__main__':
    validate()
