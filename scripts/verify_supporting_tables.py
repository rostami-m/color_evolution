#!/usr/bin/env python3
"""Verify functional counts and complete retained contrast families from seed-level data."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=root/'supporting_table_verification.json',
                    help='Write verification JSON here (parent directory must exist).')
args = parser.parse_args()
data = root/'source_data'
raw = defaultdict(list)
for row in csv.DictReader((data/'uniform_cone_responses.csv').open()):
    raw[(row['condition'], row['mode'], int(row['seed']))].append(row)
counts = list(csv.DictReader((data/'uniform_cone_sign_counts.csv').open()))
for row in counts:
    units = raw[(row['condition'], row['mode'], int(row['seed']))]
    computed = sum(float(v['S'])*(float(v['L']) + float(v['M'])) < 0 for v in units)
    assert len(units) == 8 and computed == int(row['S_vs_LM_sign_opponent_units']), row
lookup = {}
for filename in ('network_measurements.csv', 'factorial_control_measurements.csv'):
    for row in csv.DictReader((data/filename).open()):
        key = (row['condition'], row['mode'], int(row['seed']))
        lookup.setdefault(key, {}).update(row)
families = json.loads((data/'retained_contrast_families.json').read_text())
tested = 0
for family in families.values():
    ps = []
    for c in family['contrasts']:
        differences = []
        for seed, expected in c['summary']['values_by_seed'].items():
            terms = [lookup[(t['condition'], t['mode'], int(seed))][t['metric']] for t in c['terms']]
            actual = None if any(v == '' for v in terms) else sum(t['coefficient']*float(v) for t, v in zip(c['terms'], terms))
            assert (actual is None) == (expected is None), c['id']
            if actual is not None:
                assert math.isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-10), c['id']
                differences.append(actual)
        assert len(differences) == c['summary']['n'], c['id']
        assert math.isclose(sum(differences)/len(differences), c['summary']['mean'], abs_tol=1e-12, rel_tol=1e-10), c['id']
        positive, negative = sum(v > 0 for v in differences), sum(v < 0 for v in differences)
        n = positive + negative
        p = min(1., 2*sum(math.comb(n, k) for k in range(min(positive, negative)+1))/2**n) if n else 1.
        assert math.isclose(p, c['sign_test']['two_sided_p'], abs_tol=1e-12), c['id']
        ps.append(p)
        tested += 1
    adjusted, previous = [None]*len(ps), 0.
    for rank, index in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        previous = max(previous, min(1., (len(ps)-rank)*ps[index]))
        adjusted[index] = previous
    for c, p in zip(family['contrasts'], adjusted):
        assert math.isclose(p, c['sign_test']['holm_p'], abs_tol=1e-12), c['id']
summary = {}
for condition in ('S0_p9_d1', 'S0_p27_d1', 'S2_p9_d1', 'S2_p27_d1'):
    summary[condition] = {}
    for mode in ('classify', 'untrained'):
        v = [int(r['S_vs_LM_sign_opponent_units']) for r in counts if r['condition'] == condition and r['mode'] == mode]
        summary[condition][mode] = dict(mean=sum(v)/len(v), n=len(v))
result = dict(status='passed', first_layer_functional_records=len(counts),
    retained_contrasts=tested, complete_holm_families=len(families), functional_summary=summary,
    note='Intervals are retained original bootstrap intervals; counts, seed-wise contrasts, means, exact sign tests and complete-family Holm adjustments independently recomputed.')
args.output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
