"""Recalculate the manuscript statistics from the supplied frame records."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--metadata', type=Path, default=Path(__file__).resolve().parents[2] / 'metadata/geometry')
p.add_argument('--out', type=Path)
a = p.parse_args()
frames = list(csv.DictReader((a.metadata / 'runtime_geometry_frames.csv').open(newline='', encoding='utf-8-sig')))
centered_e, centered_m, differences, groups = [], [], [], {k: [] for k in ['Low', 'Intermediate', 'High']}
for pair in sorted({r['pair'] for r in frames}):
    rows = sorted([r for r in frames if r['pair'] == pair], key=lambda r: (float(r['median_error_pct']), int(r['frame'])))
    e = np.array([float(r['median_error_pct']) for r in rows])
    m = np.array([float(r['mda']) for r in rows])
    centered_e.extend(e - e.mean())
    centered_m.extend(m - m.mean())
    bins = {k: [] for k in groups}
    for i, r in enumerate(rows):
        q = (i + .5) / len(rows)
        k = 'Low' if q <= 1/3 else ('Intermediate' if q <= 2/3 else 'High')
        bins[k].append(r)
    means = {}
    for k, subset in bins.items():
        means[k] = float(np.mean([float(r['mda']) for r in subset]))
        groups[k].append((means[k], subset))
    differences.append(means['High'] - means['Low'])
rng = np.random.RandomState(20261125)
boots = np.array([rng.choice(differences, size=len(differences), replace=True).mean() for _ in range(10000)])
result = {
    'frames': len(frames), 'pairs': len(differences),
    'within_pair_demeaned_pearson': float(np.corrcoef(centered_e, centered_m)[0, 1]),
    'high_minus_low_mda_equal_pair_pp': float(np.mean(differences) * 100),
    'high_minus_low_pair_bootstrap_95ci_pp': (np.percentile(boots, [2.5, 97.5]) * 100).tolist(),
    'groups': {k: {'frames': sum(len(s) for _, s in g),
                   'median_error_pct': float(np.median([float(r['median_error_pct']) for _, s in g for r in s])),
                   'mda_pct_equal_pair': float(np.mean([m for m, _ in g]) * 100)} for k, g in groups.items()}}
reference = json.loads((a.metadata / 'association_statistics.json').read_text())
for k in ['within_pair_demeaned_pearson', 'high_minus_low_mda_equal_pair_pp', 'high_minus_low_pair_bootstrap_95ci_pp']:
    assert np.allclose(result[k], reference[k], atol=1e-10), (k, result[k], reference[k])
if a.out:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
