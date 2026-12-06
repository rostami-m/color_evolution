#!/usr/bin/env python3
"""Recompute cited 30-seed results from portable per-model records.

This is a statistical reanalysis, not retraining. Inputs are raw per-model
measurements, never saved cohort means. Uses only NumPy and SciPy, two CPU
threads, and no GPU. The complete planned and exploratory multiplicity
families are retained. Output also supports the signed-induction figure.
"""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import os
from pathlib import Path

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'
import numpy as np
from scipy.stats import binomtest


def finite(values):
    return np.array([v for v in values if v is not None and np.isfinite(v)], dtype=float)


def summary(values, seed=20261121, draws=10000):
    v = finite(values)
    if not len(v):
        return dict(n=0, mean=None, ci95=None)
    rng = np.random.default_rng(seed)
    ci = np.quantile(v[rng.integers(len(v), size=(draws, len(v)))].mean(axis=1), [.025, .975])
    return dict(n=len(v), mean=float(v.mean()), median=float(np.median(v)),
                ci95=ci.tolist(), positive=int((v > 1e-12).sum()),
                negative=int((v < -1e-12).sum()), zero=int((np.abs(v) <= 1e-12).sum()))


def sign_p(values):
    v = finite(values)
    v = v[v != 0]
    return float(binomtest(int((v > 0).sum()), len(v), .5).pvalue) if len(v) else 1.


def holm(ps):
    adjusted = np.zeros(len(ps)); previous = 0.
    for rank, i in enumerate(np.argsort(ps)):
        previous = max(previous, min(1., (len(ps)-rank)*ps[i]))
        adjusted[i] = previous
    return adjusted.tolist()


def bh(ps):
    adjusted = np.zeros(len(ps)); previous = 1.
    order = np.argsort(ps)
    for rank in range(len(ps)-1, -1, -1):
        i = order[rank]
        previous = min(previous, len(ps)*ps[i]/(rank+1))
        adjusted[i] = previous
    return adjusted.tolist()


def hashed_seed(key):
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def signflip(values, seed):
    v = finite(values); v = v[v != 0]
    if not len(v):
        return 1.
    rng = np.random.default_rng(seed); tail = 0
    for start in range(0, 65535, 2048):
        signs = rng.choice([-1., 1.], (min(2048, 65535-start), len(v)))
        tail += int((np.abs(signs@v/len(v)) >= abs(v.mean())-1e-14).sum())
    return (tail+1)/65536


def metric(row, name):
    if name.startswith('legacy_'):
        return float(np.mean(row['metrics']['legacy'][name.removeprefix('legacy_')]))
    if '/' in name:
        split, key = name.split('/')
        return row['performance'][split].get(key)
    return row['metrics'][name]


def odd(axis, field):
    lo, hi = sorted(axis['simultaneous'], key=lambda p: p['surround_contrast'])
    return None if lo[field] is None or hi[field] is None else (hi[field]-lo[field])/2


def nearest_cardinal(row):
    q = np.array(row['cardinal_axes_log_lms_degrees']) % 90
    return float(np.minimum(q, 90-q).mean())


def run(root):
    data = root/'source_data'; source = data/'original_model_records.jsonl.gz'
    manifest = json.loads((data/'original_model_records_manifest.json').read_text())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    for name, expected in manifest.get('bundle_input_sha256', {}).items():
        candidate = (root/name).resolve()
        if not candidate.is_relative_to(root.resolve()):
            raise ValueError(f'Mechanistic input path leaves source bundle: {name}')
        if not candidate.is_file() or hashlib.sha256(candidate.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Mechanistic input checksum mismatch: {name}')
    if digest != manifest['export_sha256']:
        raise ValueError('Original input export hash mismatch')
    with gzip.open(source, 'rt') as stream:
        records = [json.loads(line) for line in stream]
    if len(records) != manifest['records']:
        raise ValueError('Original input export count mismatch')
    groups = defaultdict(dict)
    for r in records:
        c = r['config']; key = c['stage'], c['condition'], r['mode']
        if c['seed'] != r['seed']:
            raise ValueError('Config/model seed mismatch')
        assert r['source'] in manifest['files']
        assert r['seed'] not in groups[key], 'Duplicate seed record'
        groups[key][r['seed']] = r
    for key, seeds in groups.items():
        if set(seeds) != set(range(30)):
            raise ValueError(f'Incomplete original 30-seed group: {key}; do not pair unmatched seeds.')
    # Seed IDs, rather than file positions, are the pairing keys.
    def rows(stage, condition, mode):
        d = groups[stage, condition, mode]
        return [d[s] for s in sorted(d)]
    def vals(stage, condition, mode, field):
        return [metric(r, field) for r in rows(stage, condition, mode)]
    def difference(a, b, field):
        left, right = groups[a], groups[b]
        return [metric(left[s], field)-metric(right[s], field) for s in sorted(left.keys() & right.keys())]
    result = dict(input_sha256=digest, source_bundle=str(root.resolve()), records=len(records),
        inference_unit='paired model/data seed; fixed source scene partition',
        seeds=sorted({r['seed'] for r in records}),
        methods={'ordinary_bootstrap': '10000 draws, seed20261121',
                 'planned_bootstrap': '2000 draws, seed0',
                 'raw_decoder_bootstrap': '2000 draws, seed0',
                 'fixed_geometry_bootstrap': '10000 draws, seed20261124',
                 'robustness_bootstrap': '10000 draws, SHA256 contrast key seed',
                 'sign_tests': 'exact binomial, remove exact ties; complete family Holm',
                 'architecture': '65535 mean sign flips; SHA256 key seed; BH within metric across24 conditions'})
    # All E1 normalized groups, classifier performance, and matched controls.
    core = {}
    for stage in ('E0_synthetic', 'E1'):
        for st, co, mode in sorted(groups):
            if st != stage: continue
            core['/'.join((st, co, mode))] = {name: summary(vals(st, co, mode, name)) for name in
                ('double_opponency_score', 'double_opponent_fraction', 'legacy_double_opponent_fraction',
                 'test/accuracy', 'test/r2', 'test/rmse_kelvin')}
    result['core_groups'] = core
    planned = {}
    for stage in ('E1', 'E5a'):
        conditions = sorted({co for st, co, m in groups if st == stage})
        if stage == 'E5a': conditions += ['p9_baseline', 'p27_fixed']
        comparisons = []
        for co in sorted(conditions):
            st = 'E1' if co in ('p9_baseline', 'p27_fixed') else stage
            v = difference((st, co, 'classify'), (st, co, 'regress'), 'double_opponent_fraction')
            comparisons.append(dict(condition=co, values=v, summary=summary(v, 0, 2000), p=sign_p(v)))
        if stage == 'E1':
            large = difference(('E1', 'p27_fixed', 'classify'), ('E1', 'p27_fixed', 'regress'), 'double_opponent_fraction')
            small = difference(('E1', 'p9_baseline', 'classify'), ('E1', 'p9_baseline', 'regress'), 'double_opponent_fraction')
            v = np.subtract(large, small).tolist()
            comparisons.append(dict(condition='PRIMARY_scale_by_objective', values=v, summary=summary(v, 0, 2000), p=sign_p(v)))
        for c, p in zip(comparisons, holm([c['p'] for c in comparisons])): c['holm_p'] = p
        planned[stage] = comparisons
    result['planned_normalized'] = planned
    # Complete exploratory architecture families (24 tests per metric).
    architecture = {}
    for name in ('legacy_double_opponent_fraction', 'double_opponency_score', 'double_opponent_fraction'):
        contrasts = []
        for c in planned['E5a']:
            co = c['condition']; st = 'E1' if co in ('p9_baseline', 'p27_fixed') else 'E5a'
            v = difference((st, co, 'classify'), (st, co, 'regress'), name)
            key = f'E5a/{co}/classify_minus_regress/{name}'
            contrasts.append(dict(condition=co, values=v, summary=summary(v, hashed_seed(key)),
                                  p=signflip(v, hashed_seed(key))))
        for c, q in zip(contrasts, bh([c['p'] for c in contrasts])): c['q_BH'] = q
        architecture[name] = dict(contrasts=contrasts, positive_significant_by_size={str(size): sum(
            c['condition'].startswith(f'p{size}_') and c['q_BH'] < .05 and c['summary']['mean'] > 0 for c in contrasts)
            for size in (9, 27)})
    result['architecture'] = architecture
    reference = {}
    optimizer = {}
    for size, co in ((9, 'p9_baseline'), (27, 'p27_fixed')):
        neutral = f'p{size}_surround_neutral'
        v = difference(('E5b', neutral, 'regress'), ('E1', co, 'regress'), 'test/r2')
        reference[str(size)] = dict(unknown={name: summary(vals('E1', co, 'regress', 'test/'+name)) for name in ('r2', 'rmse_kelvin')},
            neutral={name: summary(vals('E5b', neutral, 'regress', 'test/'+name)) for name in ('r2', 'rmse_kelvin')},
            paired_gain=summary(v, hashed_seed(f'E5b/{neutral}/regress_minus_matched_baseline/test/r2')), differences=v)
        oc = f'p{size}_optimizer'
        cv = difference(('E5c', oc, 'cma'), ('E1', co, 'untrained'), 'double_opponency_score')
        optimizer[str(size)] = dict(accuracy={m: summary(vals('E5c', oc, m, 'test/accuracy')) for m in ('cma', 'classify')},
            amplitude_fraction=summary(vals('E5c', oc, 'cma', 'legacy_double_opponent_fraction')),
            normalized_fraction=summary(vals('E5c', oc, 'cma', 'double_opponent_fraction')),
            normalized_D_minus_initialization=summary(cv, 20261121+size),
            objective_evaluations=sorted({r['optimization']['fitness_evaluations'] for r in rows('E5c', oc, 'cma')}),
            generations=sorted({r['optimization']['generations'] for r in rows('E5c', oc, 'cma')}))
    result.update(reference=reference, optimizer=optimizer)
    # Recompute every original illusion summary used by the retained figure.
    illusion_groups = {}; extra_groups = {}; far = []; distant = []; undefined = 0; total = 0
    for (stage, co, mode), seeds in sorted(groups.items()):
        if stage not in ('E1', 'E2', 'E3'): continue
        rr = [seeds[s] for s in sorted(seeds)]
        g = dict(n_networks=len(rr), axes={})
        if 'learned_or_fixed_b' in rr[0]:
            g['b'] = summary([r['learned_or_fixed_b'] for r in rr])
        for axis in ('BY', 'RG', 'luminance'):
            observations = defaultdict(list); mach_values = []
            for r in rr:
                a = r['illusions']['axes'][axis]
                for field in ('readout_shift', 'local_target_shift', 'local_interior_shift'):
                    observations['simultaneous_odd_'+field].append(odd(a, field))
                for p in a['cornsweet']:
                    for field in ('near_signed_difference', 'distant_signed_difference'):
                        observations[f'cornsweet_{p["polarity"]}_{field}'].append(p[field])
                    if p['distant_signed_difference'] is None: undefined += 1
                    else: distant.append(abs(p['distant_signed_difference']))
                for control, p in a['watercolor'].items():
                    for field in ('near_contour_shift', 'far_interior_shift'):
                        observations[f'watercolor_{control}_{field}'].append(p[field])
                    if p['far_interior_shift'] is not None: far.append(abs(p['far_interior_shift']))
                m = {p['control']: p for p in a['mach']}
                if all(m[k][f] is not None for k in ('ramp', 'reversed', 'linear') for f in ('high_join_signed_residual', 'low_join_signed_residual')):
                    delta = lambda p: p['high_join_signed_residual']-p['low_join_signed_residual']
                    mach_values.append((delta(m['ramp'])-delta(m['reversed']))/2)
            g['axes'][axis] = {name: summary(v) for name, v in observations.items()}
            extra_groups[f'{stage}/{co}/{mode}/{axis}'] = dict(mach_odd_canonical=summary(mach_values))
        total += len(rr)
        illusion_groups[f'{stage}/{co}/{mode}'] = g
    result['illusions'] = illusion_groups
    result['mach_and_contour'] = extra_groups
    result['far_checks'] = dict(total_networks=total, watercolor_finite=len(far), watercolor_max_abs=max(far),
        cornsweet_finite=len(distant), cornsweet_max_abs=max(distant), cornsweet_undefined=undefined)
    cardinals = {}
    for co in ('p9_baseline', 'p27_fixed'):
        by_mode = {m: {r['seed']: nearest_cardinal(r) for r in rows('E1', co, m)} for m in ('classify', 'untrained', 'shuffled')}
        cardinals[co] = {m: summary(list(d.values())) for m, d in by_mode.items()}
        cardinals[co]['classify_minus_shuffled'] = summary([by_mode['classify'][s]-by_mode['shuffled'][s] for s in range(30)])
    result['cardinals'] = cardinals
    result['shuffled_context_minus_intact_accuracy'] = summary(difference(('E2', 'shuffle_base', 'classify'), ('E2', 'intact_base', 'classify'), 'test/accuracy'))
    peaks = []
    for r in records:
        c = r['config']
        if c['stage'] not in ('E4', 'E4_proxy'): continue
        gray = r['cardinal_axes_reference_lms']; base = gray[2]-.5*(gray[0]+gray[1]); scale = gray[2]+.25*(gray[0]+gray[1])
        rec = dict(stage=c['stage'], condition=c['condition'], seed=r['seed'], locus=c['utility_locus'], weighting=c['weighting'], physical_range=[base-.25*scale, base+.25*scale])
        ss = r['sensitivity']['rows']; x = np.array([v['target_contrast'] for v in ss])
        for name in ('sensitivity', 'normalized_sensitivity'):
            y = np.array([v[name] if v[name] is not None else np.nan for v in ss])
            valid = np.isfinite(y).any() and np.nanmax(y) > 0 and np.nanmax(y)-np.nanmin(y) > 1e-12
            peak = float(x[np.nanargmax(y)]) if valid else None
            rec[name+'_peak_by'] = base+scale*peak if valid else None
            rec[name+'_peak_contrast'] = peak
        peaks.append(rec)
    slopes = {}
    for stage, weight in [('E4', w) for w in ('frequency', 'loss', 'both')]+[('E4_proxy', 'loss')]:
        fitted = {}
        for field in ('sensitivity_peak_by', 'normalized_sensitivity_peak_by'):
            v = []
            for seed in range(30):
                rr = [r for r in peaks if r['stage'] == stage and r['weighting'] == weight and r['seed'] == seed and r[field] is not None]
                if len(rr) == 3:
                    x = np.array([r['locus'] for r in rr]); y = np.array([r[field] for r in rr])
                    xc = x-x.mean()
                    v.append(float(xc@(y-y.mean())/(xc@xc)))
            fitted[field] = dict(**summary(v), values=v)
        slopes[stage+'/'+weight] = fitted
    result['utility_slopes'] = slopes
    result['utility_peaks'] = peaks
    # Post-training unit-level inputs already supplied with the release.
    raw = defaultdict(list)
    for p in sorted((root/'code/published_results/raw_decoding').glob('E1_*.json')):
        r = json.loads(p.read_text())
        for v in r['rows']:
            raw[(r['condition'], v['additional_pixel_noise'])].append(dict(seed=r['seed'], **v))
    decoder_metrics = ('test_classification_accuracy', 'test_illuminant_r2', 'test_illuminant_rmse_kelvin')
    result['raw_decoding'] = {f'{co}/noise{noise}': {name: summary([r[name] for r in rr], 0, 2000) for name in decoder_metrics}
                              for (co, noise), rr in raw.items()}
    result['raw_decoding_noise_changes'] = {}
    for co in ('p9_baseline', 'p27_fixed'):
        baseline = {r['seed']: r for r in raw[co, 0.]}
        for noise in (.02, .05):
            perturbed = {r['seed']: r for r in raw[co, noise]}
            if set(baseline) != set(range(30)) or set(perturbed) != set(range(30)):
                raise ValueError('Incomplete raw-decoder seed group')
            result['raw_decoding_noise_changes'][f'{co}/noise{noise}'] = {
                name: summary([perturbed[s][name]-baseline[s][name] for s in range(30)], 0, 2000)
                for name in decoder_metrics}
    diag = root/'code/reproducibility/scale_diagnostics'
    sweep = json.loads((diag/'frozen_sweep_per_seed.json').read_text())
    result['fixed_weight_BY'] = {f'{p}/d{d}': summary([r['metrics']['local_target']['normalized_shift'] for r in sweep if r['source_condition']=='p9_baseline' and r['axis']=='BY' and (r['patch_size'], r['dilation'])==(p, d)], 20261124)
                                for p, d in ((9, 1), (27, 1), (27, 3))}
    padding = json.loads((diag/'padding_per_seed.json').read_text())
    result['replicate_padding'] = {}
    for co in ('p9_baseline', 'p27_fixed', 'p27_dilated'):
        rr = [r for r in padding if r['source_condition']==co and r['padding']=='replicate']
        result['replicate_padding'][co] = {name: summary([r[name] for r in rr], 20261124) for name in ('prediction_change_fraction', 'accuracy_difference')}
        result['replicate_padding'][co]['local_BY_exactly_unchanged'] = all(r['probe_zero']['local_target']==r['probe_altered']['local_target'] for r in rr)
    identity = json.loads((diag/'identity_per_seed.json').read_text())
    precision = json.loads((diag/'identity_precision.json').read_text())['records']
    result['identity'] = dict(float32_max_logit_error=max(r['logits']['max_abs_error'] for r in identity),
        float64_pass_counts={name: sum(r[name]['allclose'] and r[name]['max_abs_error'] < 1e-12 for r in precision) for name in ('feature', 'representation', 'logits')})
    scenes = json.loads((root/'code/published_results/stages/E5f.json').read_text())['per_scene']
    result['scene_correlations'] = {str(d): {name: summary([r[name] for r in scenes if r['separation_pixels']==d]) for name in ('lm_correlation', 's_lm_correlation')} for d in (1, 64)}
    additional = list(sorted((root/'code/published_results/raw_decoding').glob('E1_*.json')))
    additional += [diag/name for name in ('frozen_sweep_per_seed.json', 'padding_per_seed.json', 'identity_per_seed.json', 'identity_precision.json')]
    additional += [root/'code/published_results/stages/E5f.json']
    result['additional_input_sha256'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in additional}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1],
                        help='Explicit portable input bundle from export_mechanistic_run.py, or this release for saved evidence.')
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Output already exists; choose a new directory to protect retained results.')
    # One explicit source bundle supplies every measurement. Fresh runs must
    # first pass export_mechanistic_run.py provenance and completeness checks.
    result = run(args.source.resolve())
    args.output.mkdir(parents=True)
    (args.output/'original_claims.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(records=result['records'], output=str(args.output.resolve()), far_checks=result['far_checks'],
        architecture={k:v['positive_significant_by_size'] for k,v in result['architecture'].items()}), indent=2))


if __name__ == '__main__':
    main()
