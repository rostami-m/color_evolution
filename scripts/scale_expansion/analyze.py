#!/usr/bin/env python3
"""Analyze the complete scene-partition and relative-support expansion.

All scene partitions are related sensitivity analyses, never pooled as forty
independent seeds or independent datasets. Main probes use one reference gray.
"""
import argparse
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'color_expansion_mpl'))
import numpy as np

MODES = ('untrained', 'classify', 'regress', 'shuffled')


LABELS = {'untrained': 'Initialization', 'classify': 'Classifier',
          'regress': 'Regressor', 'shuffled': 'Shuffled labels'}


METRICS = {
    'chromatic_amplitude': ('Chromatic amplitude', 'Mean per-filter historical chromatic magnitude; amplitude dependent.'),
    'normalized_chromatic_energy': ('Normalized chromatic energy', 'Mean per-filter chromatic energy / total filter energy.'),
    'normalized_threshold_fraction': ('Normalized above-null fraction', 'Fraction of filters with normalized spatial score above matched initialization threshold.'),
    'continuous_D': ('Continuous normalized score D', 'Mean per-filter normalized chromatic energy × axis coherence × spatial sign balance.'),
    'amplitude_opponent_count': ('Amplitude-based opponent count', 'Historical amplitude-dependent above-threshold fraction × number of filters; not a physiological cell count.'),
    'accuracy': ('Held-out classification accuracy', 'Native trained-head test accuracy; not applicable to regressor.'),
    'r2': ('Held-out illuminant R²', 'Native trained-head test R²; applicable only to regressor.'),
    'local_BY': ('Local BY induction', 'Polarity-odd local target shift: (positive-surround response minus negative-surround response)/2; original calibration retained.'),
    'local_RG': ('Local RG induction', 'Polarity-odd local target shift with unchanged RG calibration.'),
    'global_BY': ('Global BY representation shift', 'Polarity-odd pooled readout shift with original target calibration; not local filling-in.'),
    'global_RG': ('Global RG representation shift', 'Polarity-odd pooled readout shift with original target calibration; not local filling-in.'),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path, hashes):
    path = Path(path).resolve()
    raw = path.read_bytes()
    hashes[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def finite(value):
    return value is not None and math.isfinite(float(value))


def summarize(values, seeds, draws=10000, bootstrap_seed=20261203):
    """Seed bootstrap with explicit missing-value accounting and no zero fill."""
    valid = [s for s in seeds if finite(values[s])]
    missing = [s for s in seeds if s not in valid]
    vector = np.asarray([values[s] for s in valid], dtype=float)
    out = dict(mean=None, ci95=None, n=len(valid), n_total=len(seeds),
               valid_seeds=valid, undefined_seeds=missing,
               values_by_seed={str(s): float(values[s]) if finite(values[s]) else None for s in seeds})
    if len(vector):
        out['mean'] = float(vector.mean())
    if len(vector) > 1:
        rng = np.random.default_rng(bootstrap_seed)
        boot = vector[rng.integers(len(vector), size=(draws, len(vector)))].mean(axis=1)
        out['ci95'] = np.quantile(boot, [.025, .975]).tolist()
    return out


def exact_sign_test(values):
    """Two-sided exact binomial sign test; exact zeros are ties, not failures."""
    values = [float(v) for v in values if finite(v)]
    positive = sum(v > 0 for v in values)
    negative = sum(v < 0 for v in values)
    n = positive + negative
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n) if n else 1.
    return dict(two_sided_p=p if values else None, n_nonzero=n,
                n_positive=positive, n_negative=negative, n_ties=len(values) - n)


def odd_shift(row, axis, field, amplitude):
    records = row['illusions']['axes'][axis]['simultaneous']
    if len(records) != 2:
        raise ValueError('Expected exactly two polarity probes')
    plus = [r for r in records if math.isclose(r['surround_contrast'], amplitude, abs_tol=1e-12)]
    minus = [r for r in records if math.isclose(r['surround_contrast'], -amplitude, abs_tol=1e-12)]
    if len(plus) != 1 or len(minus) != 1:
        raise ValueError('Unexpected stimulus contrast or duplicate polarity')
    a, b = plus[0][field], minus[0][field]
    return (float(a) - float(b)) / 2 if finite(a) and finite(b) else None


def extract(row, amplitude):
    m = row['metrics']
    numbers = dict(chromatic_amplitude=float(np.mean(m['legacy']['chromatic_power'])),
                   normalized_chromatic_energy=m['normalized_chromatic_power'],
                   normalized_threshold_fraction=m['double_opponent_fraction'],
                   continuous_D=m['double_opponency_score'],
                   amplitude_opponent_count=m['legacy']['double_opponent_fraction'] * m['n_filters'],
                   accuracy=row['performance']['test'].get('accuracy'),
                   r2=row['performance']['test'].get('r2'))
    for key in ('chromatic_amplitude', 'normalized_chromatic_energy', 'normalized_threshold_fraction',
                'continuous_D', 'amplitude_opponent_count'):
        if not finite(numbers[key]):
            raise ValueError(f'Nonfinite required weight metric: {key}')
    performance_key = 'r2' if row['mode'] == 'regress' else 'accuracy'
    if not finite(numbers[performance_key]):
        raise ValueError(f'Missing required native performance: {performance_key}')
    if m['n_filters'] != 8:
        raise ValueError('Filter count differs from the frozen architecture')
    for axis in ('BY', 'RG'):
        numbers['local_' + axis] = odd_shift(row, axis, 'local_target_shift', amplitude)
        numbers['global_' + axis] = odd_shift(row, axis, 'readout_shift', amplitude)
    return numbers


def holm_family(contrasts, field='holm_p'):
    """Retain the entire prespecified family, including untestable contrasts."""
    order = sorted(range(len(contrasts)), key=lambda i: contrasts[i]['sign_test']['two_sided_p']
                   if contrasts[i]['sign_test']['two_sided_p'] is not None else 1.)
    maximum = 0.
    for rank, index in enumerate(order):
        test = contrasts[index]['sign_test']
        p = test['two_sided_p']
        maximum = max(maximum, (len(contrasts) - rank) * (p if p is not None else 1.))
        test[field] = min(1., maximum) if p is not None else None
        test['holm_family_size'] = len(contrasts)


def paired_linear_contrast(ident, label, terms, seeds, draws, bootstrap_seed, expected_direction):
    """Evaluate linear contrast only on seeds valid for every operand."""
    delta = {seed: sum(coefficient * float(vector[seed]) for coefficient, vector in terms)
             if all(finite(vector[seed]) for _, vector in terms) else None for seed in seeds}
    return dict(id=ident, label=label, expected_direction=expected_direction,
                summary=summarize(delta, seeds, draws, bootstrap_seed),
                sign_test=exact_sign_test(delta.values()))

SEEDS = list(range(50, 60))
SPLITS = ['S0', 'S1', 'S2', 'S3']
BASE_SIZES = [9, 15, 45]
GEOMETRIES = [(s, 1) for s in (9, 15, 21, 27, 45, 63, 81)] + [(27, 3), (45, 5), (63, 7), (81, 9)]


def cond(split, size, dilation=1):
    return f'{split}_p{size}_d{dilation}'


def expected_conditions():
    descriptors = [(s, p, 1) for s in SPLITS for p in BASE_SIZES] + [('S0', 27, 1), ('S0', 27, 3), ('S0', 45, 5)]
    return {cond(s, p, d): dict(partition=s, patch_size=p, dilation=d) for s, p, d in descriptors}


def plan_from_protocol(design):
    conditions = expected_conditions()
    declared = {r['condition']: {k: r[k] for k in ('partition', 'patch_size', 'dilation')} for r in design['conditions']}
    if declared != conditions or len(design['conditions']) != 15:
        raise ValueError('All fifteen prespecified conditions must be present exactly once')
    training, specification = design['training'], design['analysis']
    if training['seeds'] != SEEDS or training['models'] != list(MODES):
        raise ValueError('Expansion requires fresh seeds 50–59 and all four modes')
    if specification['bootstrap_draws'] != 10000 or specification['bootstrap_seed'] != 20261204:
        raise ValueError('Resampling specification changed')
    if [specification[k] for k in ('confirmation_family_size', 'control_family_size', 'support_family_size')] != [16, 12, 4]:
        raise ValueError('Multiplicity families must remain sixteen, twelve, and four')
    if set(design['partitions']) != set(SPLITS):
        raise ValueError('Four scene partitions are required')
    frequencies = {role: {i: 0 for i in range(1, 9)} for role in ('train', 'validation', 'test')}
    for split, part in design['partitions'].items():
        for role, count in [('train', 4), ('validation', 2), ('test', 2)]:
            if len(part[role]) != count:
                raise ValueError('Every scene split must have four train, two validation, two test scenes')
            for scene in part[role]:
                if scene not in frequencies[role]:
                    raise ValueError('Unexpected scene identifier')
                frequencies[role][scene] += 1
        if sorted(part['train'] + part['validation'] + part['test']) != list(range(1, 9)):
            raise ValueError('Scene roles overlap or omit a scene within a partition')
    if any(n != (2 if role == 'train' else 1) for role, counts in frequencies.items() for n in counts.values()):
        raise ValueError('Scene role balance differs from the four-partition design')
    sweep = design['frozen_sweep']
    if [tuple(x) for x in sweep['probe_geometries']] != GEOMETRIES or sweep['axes'] != ['BY', 'RG']:
        raise ValueError('Probe geometries or axes differ from the fixed plan')
    if len(sweep['reference_gray_lms']) != 3 or not all(finite(v) for v in sweep['reference_gray_lms']):
        raise ValueError('A finite common reference gray is required')
    return dict(conditions=conditions, seeds=SEEDS, splits=SPLITS, draws=10000, bootstrap_seed=20261204,
                reference_gray=sweep['reference_gray_lms'])


def robust_summary(values, seeds=SEEDS, draws=10000, bootstrap_seed=20261204):
    out = summarize(values, seeds, draws, bootstrap_seed)
    vector = np.asarray([values[s] for s in out['valid_seeds']], dtype=float)
    out.update(median=None, median_ci95=None, minimum=None, maximum=None, negative_count=0)
    if len(vector):
        out.update(median=float(np.median(vector)), minimum=float(np.min(vector)), maximum=float(np.max(vector)),
                   negative_count=int(np.sum(vector < 0)))
    if len(vector) > 1:
        rng = np.random.default_rng(bootstrap_seed)
        bootstrap = vector[rng.integers(len(vector), size=(draws, len(vector)))]
        out['median_ci95'] = np.quantile(np.median(bootstrap, axis=1), [.025, .975]).tolist()
    return out


def verify_sources(run, protocol, design, plan, hashes):
    code_root = Path(__file__).resolve().parents[2]
    freeze = read_json(run / 'freeze.json', hashes)
    if freeze['files'].get(str(protocol)) != sha256(protocol):
        raise ValueError('Protocol differs from the frozen run')
    for relative, expected in design['scientific_source_sha256'].items():
        path = code_root / relative
        if sha256(path) != expected:
            raise ValueError(f'Frozen scientific source changed: {path}')
        hashes[str(path)] = expected
    for name, expected in freeze['files'].items():
        path = Path(name)
        if path.suffix in ('.py', '.json') and (code_root in path.parents or path.parent == run / 'configs'):
            if sha256(path) != expected:
                raise ValueError(f'Frozen source/configuration changed: {path}')
            hashes[str(path)] = expected
    audit = read_json(run / 'completion_audit.json', hashes)
    if audit.get('status') != 'passed' or audit.get('protocol_sha256') != sha256(protocol):
        raise ValueError('A passing completion audit for this protocol is required')
    if [audit.get(k) for k in ('completed_jobs', 'model_json_records', 'model_checkpoints')] != [150, 600, 600]:
        raise ValueError('Completion audit must cover all 150 jobs and 600 networks')
    result = {}
    expected_job_ids = {f'E1_{condition}_s{seed:02d}' for condition in plan['conditions'] for seed in SEEDS}
    configs = list((run / 'configs').glob('*.json'))
    if {p.stem for p in configs} != expected_job_ids or len(configs) != 150:
        raise ValueError('Configuration cohort is incomplete or contains unexpected jobs')
    for condition, descriptor in plan['conditions'].items():
        for seed in SEEDS:
            ident = f'E1_{condition}_s{seed:02d}'
            config = read_json(run / 'configs' / f'{ident}.json', hashes)
            required = dict(id=ident, stage='E1', seed=seed, condition=condition,
                            patch_size=descriptor['patch_size'], dilation=descriptor['dilation'], noise='iid',
                            n_train=4000, n_validation=800, n_test=1000, epochs=80, batch_size=128,
                            models=list(MODES), probes=True, decode=True, training_device='mps')
            if any(config.get(k) != v for k, v in required.items()):
                raise ValueError(f'Unexpected training configuration: {ident}')
            job = run / 'jobs' / ident
            done = read_json(job / 'done.json', hashes)
            if done.get('status') != 'complete' or done.get('models') != list(MODES) or done.get('config_sha256') != hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest():
                raise ValueError(f'Incomplete or mismatched job: {ident}')
            for mode in MODES:
                path = job / f'{mode}.json'
                row = read_json(path, hashes)
                checkpoint = job / f'{mode}.pt'
                hashes[str(checkpoint)] = sha256(checkpoint)
                if any(audit['source_files_sha256'].get(str(p)) != hashes[str(p)] for p in (path, checkpoint)):
                    raise ValueError('Native artifacts changed after the completion audit')
                if row['config'] != config or row['seed'] != seed or row['mode'] != mode:
                    raise ValueError('Native result identity/configuration mismatch')
                device = 'cpu_initialization' if mode == 'untrained' else 'mps'
                if row.get('training_device') != device or row.get('analysis_device') != 'cpu' or row.get('precision') != 'float32':
                    raise ValueError('Mixed precision or backend')
                if mode != 'untrained' and (len(row['learning_curve']) != 80 or row['learning_curve'][-1]['epoch'] != 80):
                    raise ValueError('Incomplete training epochs')
                geo = row['illusions']['geometry']
                if geo['patch_size'] != descriptor['patch_size'] or geo['target_size'] != descriptor['patch_size']//3 or row['illusions']['receptive_field_radius'] != descriptor['dilation']:
                    raise ValueError('Native result geometry mismatch')
                if not math.isclose(row['illusions']['contrast_amplitude'], .15, abs_tol=1e-12):
                    raise ValueError('Unexpected native contrast')
                result[(condition, seed, mode)] = row
    return result


def load_sweep(rows_path, summary_path, run, protocol, plan, native, hashes):
    rows = read_json(rows_path, hashes)
    summary = read_json(summary_path, hashes)
    if summary.get('status') != 'complete' or summary.get('source_run') != str(run) or summary.get('protocol_sha256') != sha256(protocol):
        raise ValueError('Sweep is incomplete or describes a different run/protocol')
    if [summary.get(k) for k in ('n_source_networks', 'n_sweep_rows', 'n_native_gray_rows')] != [600, 13200, 1200]:
        raise ValueError('Sweep counts must include all 600 networks')
    if summary.get('frozen_sweep_rows_sha256') != sha256(rows_path):
        raise ValueError('Raw sweep checksum mismatch')
    compatibility = summary.get('native_compatibility', {})
    if compatibility.get('passed') is not True or compatibility.get('checks') != 6000 or compatibility.get('native_axis_rows') != 1200:
        raise ValueError('Native-gray parity audit must pass all 6000 checks')
    if summary.get('reference_gray_lms') != plan['reference_gray']:
        raise ValueError('Sweep reference gray differs from the protocol')
    native_rows = Path(rows_path).parent / 'native_gray_probe_per_seed.json'
    if summary.get('native_gray_probe_rows_sha256') != sha256(native_rows):
        raise ValueError('Native-gray parity rows changed since the completed sweep')
    hashes[str(native_rows)] = sha256(native_rows)
    for condition, seed, mode in native:
        for ext in ('json', 'pt'):
            path = run / 'jobs' / f'E1_{condition}_s{seed:02d}' / f'{mode}.{ext}'
            if summary.get('source_hashes', {}).get(str(path)) != sha256(path):
                raise ValueError('Source artifact changed after the completed sweep')
    expected = {(c, s, m, p, d, a) for c in plan['conditions'] for s in SEEDS for m in MODES for p, d in GEOMETRIES for a in ('BY', 'RG')}
    index = {}
    for row in rows:
        key = (row['source_condition'], row['seed'], row['mode'], row['patch_size'], row['dilation'], row['axis'])
        if key in index or key not in expected:
            raise ValueError('Duplicate or unexpected sweep row')
        c, seed, mode, p, d, axis = key
        descriptor = plan['conditions'][c]
        if (row['split'], row['training_patch_size'], row['training_dilation']) != (descriptor['partition'], descriptor['patch_size'], descriptor['dilation']):
            raise ValueError('Sweep training identity disagrees with condition')
        if row['probe_gray_kind'] != 'common_original_training_gray' or row['probe_gray_lms'] != plan['reference_gray']:
            raise ValueError('Every main probe must use the identical common reference gray')
        if row['target_size'] != p//3 or row['source_config'] != native[(c, seed, mode)]['config']:
            raise ValueError('Sweep source configuration or target geometry mismatch')
        checkpoint = run / 'jobs' / f'E1_{c}_s{seed:02d}' / f'{mode}.pt'
        if Path(row['source_checkpoint']).resolve() != checkpoint or row['source_checkpoint_sha256'] != hashes[str(checkpoint)]:
            raise ValueError('Sweep checkpoint identity/hash mismatch')
        for scope in ('local_target', 'global_representation', 'local_interior'):
            block = row['metrics'][scope]
            if block['normalized_shift'] is not None and not finite(block['normalized_shift']):
                raise ValueError('Undefined calibrations must be null')
            if not all(finite(block[k]) for k in ('raw_signed_projection', 'calibration_squared_norm')):
                raise ValueError('Raw projected response/calibration norm must be finite')
            if not all(finite(v) for k in ('raw_delta', 'calibration_slope') for v in block[k]):
                raise ValueError('Raw feature/calibration vectors must be finite')
        index[key] = row
    if set(index) != expected:
        raise ValueError('Incomplete sweep cohort')
    return index, summary


def vector(index, condition, mode, probe=9, dilation=1, axis='BY', scope='local_target', metric='normalized_shift'):
    values = {}
    for seed in SEEDS:
        block = index[(condition, seed, mode, probe, dilation, axis)]['metrics'][scope]
        values[seed] = math.sqrt(sum(v*v for v in block['raw_delta'])) if metric == 'raw_delta_norm' else block[metric]
    return values


def infer(native_metrics, sweep, plan):
    results = []
    controls = []
    weights = lambda c, metric: {s: native_metrics[(c, s, 'classify')][metric] for s in SEEDS}
    for split in SPLITS:
        c9, c15, c45 = [cond(split, size) for size in BASE_SIZES]
        common = lambda c, mode='classify': vector(sweep, c, mode)
        native_probe = lambda c, p: vector(sweep, c, 'classify', p)
        specs = [('H1', 'Common-9 response, training 15−9', [(1, common(c15)), (-1, common(c9))], 'positive'),
                 ('H2', 'Common-gray native-geometry response, 45−9', [(1, native_probe(c45,45)), (-1, native_probe(c9,9))], 'negative'),
                 ('H3', 'Amplitude-based opponent count, training 15−9', [(1, weights(c15,'amplitude_opponent_count')), (-1, weights(c9,'amplitude_opponent_count'))], 'negative'),
                 ('H4', 'Common-9 early change (15−9) minus later change (45−15)', [(2,common(c15)),(-1,common(c9)),(-1,common(c45))], 'positive')]
        for h, label, terms, direction in specs:
            row = paired_linear_contrast(f'{split}/{h}', label, terms, SEEDS, plan['draws'], plan['bootstrap_seed'], direction)
            row['partition'], row['hypothesis'] = split, h
            row['summary'] = robust_summary({int(s):v for s,v in row['summary']['values_by_seed'].items()})
            results.append(row)
        for control in ('untrained', 'regress', 'shuffled'):
            terms = [(1,common(c45)),(-1,common(c9)),(-1,common(c45,control)),(1,common(c9,control))]
            row = paired_linear_contrast(f'{split}/classify_minus_{control}', 'Classifier-minus-control common-9 training change (45−9)', terms, SEEDS, plan['draws'], plan['bootstrap_seed'], 'unspecified')
            row['partition'], row['control_mode'] = split, control
            row['summary'] = robust_summary({int(s):v for s,v in row['summary']['values_by_seed'].items()})
            controls.append(row)
    support = []
    for p,d in [(27,3),(45,5)]:
        a,b=cond('S0',p,d),cond('S0',p,1)
        for metric in ('common9_BY','amplitude_opponent_count'):
            va,vb = (vector(sweep,a,'classify'),vector(sweep,b,'classify')) if metric=='common9_BY' else (weights(a,metric),weights(b,metric))
            row = paired_linear_contrast(f'S0/p{p}_d{d}_minus_d1/{metric}', f'S0 training support: {p}/d{d} minus {p}/d1, {metric}',[(1,va),(-1,vb)],SEEDS,plan['draws'],plan['bootstrap_seed'],'unspecified')
            row['summary'] = robust_summary({int(s):v for s,v in row['summary']['values_by_seed'].items()})
            support.append(row)
    for family in (results,controls,support):
        holm_family(family)
        for row in family:
            row['sign_test']['sign_estimand'] = 'Balance of positive and negative nonzero paired differences'
            row['mean_direction'] = None if row['summary']['mean'] is None else ('positive' if row['summary']['mean']>0 else 'negative' if row['summary']['mean']<0 else 'zero')
    consistency = {h:dict(partitions=[r['partition'] for r in results if r['hypothesis']==h],
                         mean_directions=[r['mean_direction'] for r in results if r['hypothesis']==h],
                         holm_p=[r['sign_test']['holm_p'] for r in results if r['hypothesis']==h],
                         interpretation='Descriptive consistency across related partitions; no pooled estimate or independent-dataset replication test') for h in ['H1','H2','H3','H4']}
    return dict(primary_family=results, control_family=controls, support_family=support, partition_consistency=consistency)


def summarize_all(native, sweep, plan):
    measurements, per_network = {}, []
    for condition, descriptor in plan['conditions'].items():
        for mode in MODES:
            metrics_by_seed = {}
            for seed in SEEDS:
                row = native[(condition, seed, mode)]
                metrics = extract(row, .15)
                # These four responses retain the production training-gray
                # identity and cannot enter common-reference inference.
                for field in ('local_BY','local_RG','global_BY','global_RG'):
                    metrics['production_native_gray_' + field] = metrics.pop(field)
                for axis in ('BY','RG'):
                    for scope, short in [('local_target','local'),('global_representation','global')]:
                        common = sweep[(condition,seed,mode,9,1,axis)]['metrics'][scope]
                        native_geometry = sweep[(condition,seed,mode,descriptor['patch_size'],descriptor['dilation'],axis)]['metrics'][scope]
                        metrics[f'common9_{short}_{axis}'] = common['normalized_shift']
                        metrics[f'reference_gray_native_{short}_{axis}'] = native_geometry['normalized_shift']
                    local = sweep[(condition,seed,mode,9,1,axis)]['metrics']['local_target']
                    for field in ('raw_signed_projection','calibration_squared_norm'):
                        metrics[f'common9_{axis}_{field}'] = local[field]
                    metrics[f'common9_{axis}_raw_delta_norm'] = float(np.linalg.norm(local['raw_delta']))
                if mode == 'regress':
                    for part in ('train','validation','test','illuminant_extrapolation'):
                        for field in ('r2','rmse_kelvin'):
                            metrics[f'performance_{part}_{field}'] = row['performance'].get(part,{}).get(field)
                metrics_by_seed[seed] = metrics
                per_network.append(dict(condition=condition,partition=descriptor['partition'],
                                        patch_size=descriptor['patch_size'],dilation=descriptor['dilation'],seed=seed,mode=mode,
                                        validation_gate=row.get('validation_gate'),
                                        production_gray_lms=row['cardinal_axes_reference_lms'],metrics=metrics))
            keys = sorted(set(k for r in metrics_by_seed.values() for k in r))
            # Planned calibration measurements remain explicit even if every
            # seed is undefined. An absent key would hide its denominator and
            # make downstream tables/figures silently incomplete or fail.
            summaries = {k: robust_summary({s:metrics_by_seed[s].get(k) for s in SEEDS}) for k in keys}
            measurements[f'{condition}/{mode}'] = dict(condition=condition,mode=mode,**descriptor,metrics=summaries)
    # Comparisons share a single valid seed set across their three sizes.
    curves = {}
    for split in SPLITS:
        for mode in MODES:
            for metric in ('common9_local_BY','reference_gray_native_local_BY','amplitude_opponent_count',
                           'chromatic_amplitude','continuous_D','normalized_threshold_fraction','accuracy','r2'):
                if (metric=='r2' and mode!='regress') or (metric=='accuracy' and mode=='regress'):
                    continue
                source = {size:{s:next(r['metrics'].get(metric) for r in per_network if r['condition']==cond(split,size) and r['mode']==mode and r['seed']==s)
                               for s in SEEDS} for size in BASE_SIZES}
                valid = [s for s in SEEDS if all(finite(source[size][s]) for size in BASE_SIZES)]
                summaries = {str(size):robust_summary({s:source[size][s] if s in valid else None for s in SEEDS}) for size in BASE_SIZES}
                curves[f'{split}/{mode}/{metric}'] = dict(partition=split,mode=mode,metric=metric,sizes=BASE_SIZES,
                                                        common_valid_seeds=valid,n_common=len(valid),per_size=summaries)
    return measurements, per_network, curves


def prediction_diagnostics(run, protocol, plan, hashes):
    path = run / 'regression_prediction_audit.json'
    audit = read_json(path,hashes)
    if audit.get('status') != 'passed' or audit.get('model_count') != 150:
        raise ValueError('Complete independent prediction audit required for all 150 regressors')
    if audit.get('protocol_sha256') != sha256(protocol):
        raise ValueError('Prediction audit protocol differs')
    for name, expected_hash in audit.get('source_files_sha256',{}).items():
        if sha256(name) != expected_hash:
            raise ValueError('Prediction audit source artifact changed')
        hashes[str(Path(name).resolve())]=expected_hash
    required_sources={str(run/'jobs'/f'E1_{c}_s{s:02d}'/f'regress.{ext}')
                      for c in plan['conditions'] for s in SEEDS for ext in ('json','pt')}
    if not required_sources.issubset(audit.get('source_files_sha256',{})):
        raise ValueError('Prediction audit must cover every regressor result and checkpoint')
    prediction_path=Path(audit['per_trial_predictions']).resolve()
    if sha256(prediction_path)!=audit['per_trial_predictions_sha256']:
        raise ValueError('Per-trial predictions changed after the independent audit')
    hashes[str(prediction_path)]=sha256(prediction_path)
    expected = {(condition,seed) for condition in plan['conditions'] for seed in SEEDS}
    index = {}
    for row in audit['rows']:
        key=(row['condition'],row['seed'])
        if key not in expected or key in index or not row['all_finite'] or row['n_test'] != 1000:
            raise ValueError('Incomplete or invalid regression prediction audit')
        if row['partition'] != plan['conditions'][row['condition']]['partition']:
            raise ValueError('Regression prediction partition mismatch')
        index[key]=row
    if set(index) != expected:
        raise ValueError('Missing regressor prediction diagnostics')
    summaries={}
    for condition in plan['conditions']:
        summary={}
        for metric in ('predictions_below_zero','predictions_below_3000','predictions_above_25000'):
            summary[metric+'_fraction']=robust_summary({s:index[(condition,s)][metric]/index[(condition,s)]['n_test'] for s in SEEDS})
        summary['negative_predictions_total']=sum(index[(condition,s)]['predictions_below_zero'] for s in SEEDS)
        summary['test_predictions_total']=sum(index[(condition,s)]['n_test'] for s in SEEDS)
        summary['n_models_with_negative_predictions']=sum(index[(condition,s)]['predictions_below_zero']>0 for s in SEEDS)
        summary['native_r2_negative_models']=sum(index[(condition,s)]['recorded_metrics']['r2']<0 for s in SEEDS)
        summaries[condition]=summary
    return dict(status='passed',path=str(path),model_count=150,per_condition=summaries,
                caveat='Negative predictions and errors describe the complete trained cohort. They do not by themselves establish optimization failure, its cause, or justify excluding a model.')


def initialization_invariance(sweep,plan):
    maximum=0.
    checks=0
    for seed in SEEDS:
        for axis in ('BY','RG'):
            baseline=sweep[(cond('S0',9),seed,'untrained',9,1,axis)]['metrics']['local_target']
            for condition in plan['conditions']:
                current=sweep[(condition,seed,'untrained',9,1,axis)]['metrics']['local_target']
                for key in ('normalized_shift','raw_signed_projection','calibration_squared_norm'):
                    a,b=baseline[key],current[key]
                    if (a is None)!=(b is None):
                        raise ValueError('Initialization calibration validity differs across common-gray conditions')
                    if a is not None:
                        difference=abs(a-b);maximum=max(maximum,difference)
                        if not np.isclose(a,b,atol=1e-6,rtol=1e-5):
                            raise ValueError('Same-seed initialization common9 responses differ across conditions')
                    checks+=1
    return dict(status='passed',checks=checks,max_absolute_difference=maximum,
                interpretation='Numerical same-seed control across fifteen conditions using identical 9/d1 probes and common reference gray; not a statistical hypothesis.')


def historical_context(design,hashes):
    contexts=[]
    paths=design['inputs'].get('historical_summary_paths',[])
    if isinstance(paths,dict):
        paths=list(paths.values())
    for name in paths:
        row=read_json(name,hashes)
        contexts.append(dict(path=str(Path(name).resolve()),status=row.get('status'),study=row.get('study'),
                             seeds=row.get('seeds'),original_primary_comparison=row.get('original_primary_comparison'),
                             confirmation=row.get('confirmation'),
                             use='Separate historical context only; no observations are pooled with this expansion.'))
    return contexts


def draw_figures(artifact,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    colors=dict(zip(MODES,['#777777','#167b9b','#bc581e','#9656a3']))
    def draw(ax,rows,xs,color,label,style='o-'):
        means=[r['mean'] if r['mean'] is not None else np.nan for r in rows]
        ci=np.array([r['ci95'] if r['ci95'] is not None else [np.nan,np.nan] for r in rows])
        ax.plot(xs,means,style,color=color,label=label,markersize=4)
        ax.vlines(xs,ci[:,0],ci[:,1],color=color,lw=1)
        ax.spines[['top','right']].set_visible(False)
        ax.axhline(0,color='#cccccc',lw=.6)
    def curve(split,mode,metric):
        return artifact['curves'][f'{split}/{mode}/{metric}']
    fig,axes=plt.subplots(2,4,figsize=(16,8))
    for col,split in enumerate(SPLITS):
        for mode in MODES:
            c=curve(split,mode,'common9_local_BY')
            draw(axes[0,col],[c['per_size'][str(s)] for s in BASE_SIZES],BASE_SIZES,colors[mode],f"{LABELS[mode]} n={c['n_common']}")
        for metric,label,color in [('common9_local_BY','Common 9×9','#bc581e'),('reference_gray_native_local_BY','Native geometry','#167b9b')]:
            c=curve(split,'classify',metric)
            draw(axes[1,col],[c['per_size'][str(s)] for s in BASE_SIZES],BASE_SIZES,color,f"{label} n={c['n_common']}")
        for row in range(2):
            axes[row,col].set(title=f'{split}: '+('all modes, same probe' if row==0 else 'classifier probe geometry'),
                              xlabel='Training patch width',xticks=BASE_SIZES)
            axes[row,col].legend(frameon=False,fontsize=8)
    axes[0,0].set_ylabel('Calibrated local BY response');axes[1,0].set_ylabel('Calibrated local BY response')
    fig.suptitle('Scene-partition sensitivity: common-probe learning and native-geometry responses')
    fig.text(.5,.01,'Identical reference gray for all main probes. Means and descriptive 95% seed-bootstrap intervals.\n'
             'Each curve uses its common-valid seeds across three sizes; the four overlapping partitions are shown separately and never pooled.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.96));fig.savefig(output/'partition_size_curves.pdf');fig.savefig(output/'partition_size_curves.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(16,8))
    metrics=[('amplitude_opponent_count','Amplitude-based opponent count'),('continuous_D','Normalized spatial score D'),
             ('chromatic_amplitude','Chromatic amplitude'),('normalized_threshold_fraction','Normalized above-null fraction'),
             ('accuracy','Classifier accuracy'),('r2','Regressor held-out R²'),
             ('common9_BY_raw_delta_norm','Common-9 raw shift norm'),('common9_BY_calibration_squared_norm','Common-9 calibration squared norm')]
    split_colors=['#167b9b','#bc581e','#9656a3','#458b42']
    for ax,(metric,title) in zip(axes.flat,metrics):
        mode='regress' if metric=='r2' else 'classify'
        for split,color in zip(SPLITS,split_colors):
            rows=[artifact['measurements'][f'{cond(split,s)}/{mode}']['metrics'][metric] for s in BASE_SIZES]
            draw(ax,rows,BASE_SIZES,color,split)
            if metric=='r2':
                ax.plot(BASE_SIZES,[r['median'] for r in rows],'x--',color=color,alpha=.8)
        ax.set(title=title,xlabel='Training patch width',xticks=BASE_SIZES)
    axes.flat[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Weight organization, performance, and raw-response diagnostics by scene partition')
    fig.text(.5,.015,'Means and descriptive 95% seed-bootstrap intervals; all seeds retained. R² panels additionally show medians as dashed crosses.\n'
             'Calibration and raw shift norms are different quantities, not directly comparable magnitudes. Accuracy and R² use native data-partition test sets.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.96));fig.savefig(output/'representation_performance_diagnostics.pdf');fig.savefig(output/'representation_performance_diagnostics.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.8))
    supportconditions=[cond('S0',9),cond('S0',27),cond('S0',27,3),cond('S0',45),cond('S0',45,5)]
    labels=['9/d1','27/d1','27/d3','45/d1','45/d5']
    for ax,metric,title in zip(axes,['common9_local_BY','amplitude_opponent_count','continuous_D'],
                             ['Common 9×9 local BY response','Amplitude-based opponent count','Normalized spatial score D']):
        for mode in MODES:
            rows=[artifact['measurements'][f'{c}/{mode}']['metrics'][metric] for c in supportconditions]
            draw(ax,rows,list(range(5)),colors[mode],LABELS[mode])
        ax.set(title=title,xticks=range(5),xticklabels=labels,xlabel='Training patch / dilation')
        ax.tick_params(axis='x',rotation=20)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('S0 relative-support training controls')
    fig.text(.5,.01,'Means and descriptive 95% seed-bootstrap intervals; ten seeds per arm, valid calibration n in tables.\n'
             'Support-trained networks are evaluated on the identical 9/d1 probe. The four specified classifier contrasts form a separate Holm family.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.09,1,.94));fig.savefig(output/'support_training_controls.pdf');fig.savefig(output/'support_training_controls.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for ax,h in zip(axes.flat,['H1','H2','H3','H4']):
        rows=[r for r in artifact['inference']['primary_family'] if r['hypothesis']==h]
        ylabels=[]
        for i,row in enumerate(rows):
            s=row['summary'];p=row['sign_test']['holm_p']
            if s['mean'] is not None:
                ax.plot(s['mean'],i,'o',color=split_colors[i]);
                if s['ci95']: ax.hlines(i,*s['ci95'],color=split_colors[i],lw=2)
            ptext=f'{p:.3g}' if p is not None else 'undefined'
            ylabels.append(f"{SPLITS[i]}\nn={s['n']}; Holm p={ptext}")
        titles={'H1':'H1: Common-9 response\nTraining 15−9',
                'H2':'H2: Common-gray native-geometry response\nTraining 45−9',
                'H3':'H3: Amplitude-based opponent count\nTraining 15−9',
                'H4':'H4: Common-9 early change minus later change\n(15−9) − (45−15)'}
        ax.set(title=titles[h],yticks=range(4),yticklabels=ylabels,ylim=(-.5,3.5),xlabel='Paired mean difference')
        ax.tick_params(axis='y',labelsize=8)
        ax.axvline(0,color='#999999',lw=.8);ax.spines[['top','right']].set_visible(False)
        ax.title.set_fontsize(9)
    fig.suptitle('Prespecified contrasts: one Holm family across four hypotheses and four partitions')
    fig.text(.5,.01,'95% paired-seed bootstrap intervals estimate mean effects; two-sided exact sign tests assess paired direction.\n'
             'Partitions overlap and are not independent datasets. H4 compares unequal 6- and 30-pixel intervals; no plateau or equivalence claim.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.96));fig.savefig(output/'prespecified_contrasts.pdf');fig.savefig(output/'prespecified_contrasts.png',dpi=180);plt.close(fig)


def write_outputs(artifact,output):
    def fmt(value):
        return 'undefined' if value is None else f'{value:.6g}'
    def interval(row):
        return fmt(row['mean'])+(' ['+', '.join(fmt(x) for x in row['ci95'])+']' if row['ci95'] else '')+f"; n={row['n']}/{row['n_total']}"
    lines=['# Scene-partition and relative-support expansion','','All 150 jobs, 600 networks, and 13,200 common-gray probe rows are complete. '
           'The four balanced scene partitions overlap; every partition is analyzed separately. Seeds 50–59 are fresh, and no historical observations are pooled.',
           '', 'Main response comparisons use the same original-training reference gray across every partition. Production native-gray responses '
           'are retained under explicit production_native_gray names and checked independently with 1,200 native-gray rows and 6,000 scalar comparisons.',
           '', 'Means and medians with 95% seed-bootstrap intervals condition on each scene partition. Undefined calibration is excluded only from the '
           'contrast requiring it; all seed identities and denominators are retained. Accuracy, error, or validation gates never select the analyzed cohort.', '']
    for family,title,description in [('primary_family','Primary partition-sensitivity family','Sixteen two-sided exact paired sign tests, Holm-adjusted together.'),
                                     ('control_family','Secondary control interactions','Twelve classifier-minus-control size interactions, Holm-adjusted together.'),
                                     ('support_family','Secondary S0 training-support contrasts','Four nondirectional common-probe/count contrasts, Holm-adjusted together.')]:
        lines += ['## '+title,'',description,'','| Contrast | Mean difference [95% CI], valid n | Median | Expected direction | Sign p | Holm p | + / − / ties |','|---|---|---|---|---|---|---|']
        for row in artifact['inference'][family]:
            t=row['sign_test']
            lines.append(f"| {row['id']}: {row['label']} | {interval(row['summary'])} | {fmt(row['summary']['median'])} | {row['expected_direction']} | {fmt(t['two_sided_p'])} | {fmt(t['holm_p'])} | {t['n_positive']} / {t['n_negative']} / {t['n_ties']} |")
    lines += ['', 'Sign tests concern positive versus negative nonzero paired differences; intervals concern mean differences, so their conclusions can differ. '
              'H4 means the early change exceeds the later change when positive. It must be interpreted with H1 and the complete curve; it does not establish '
              'monotonic growth, equal per-pixel slopes, a precise transition, saturation, or equivalence. Consistency across related partitions is descriptive, '
              'not an additional omnibus test or forty independent replicates.', '', '## Complete measurement table', '',
              '| Condition / mode | Common-9 BY | Common-gray native BY | Count | Chromatic amplitude | D | Accuracy / R² |', '|---|---|---|---|---|---|---|']
    for key,row in artifact['measurements'].items():
        m=row['metrics'];perf='r2' if row['mode']=='regress' else 'accuracy'
        lines.append('| '+key+' | '+' | '.join(interval(m[k]) for k in ['common9_local_BY','reference_gray_native_local_BY','amplitude_opponent_count','chromatic_amplitude','continuous_D',perf])+' |')
    lines += ['', '## Regression performance and prediction audit', '',
              'The independent audit re-evaluates all 150 regressor checkpoints. Negative R², negative physical predictions, extremes, and failed validation '
              'gates remain in the cohort. Mean R² can be sensitive to outliers; the table reports medians and the full JSON includes median-bootstrap intervals, '
              'minimum/maximum, seed values, train/validation/test/extrapolation errors, and calibrated-response diagnostics.', '',
              '| Condition | Mean test R² [95% CI] | Median R² | Range | Models R²<0 | Models with negative predictions | Negative predictions / total |',
              '|---|---|---|---|---|---|---|']
    for condition,row in artifact['prediction_diagnostics']['per_condition'].items():
        r=artifact['measurements'][condition+'/regress']['metrics']['r2']
        lines.append(f"| {condition} | {interval(r)} | {fmt(r['median'])} | {fmt(r['minimum'])} to {fmt(r['maximum'])} | {row['native_r2_negative_models']} | {row['n_models_with_negative_predictions']} | {row['negative_predictions_total']} / {row['test_predictions_total']} |")
    lines += ['', 'These diagnostics do not establish the cause of poor prediction, justify deleting an outlier, or demonstrate equal successful optimization '
              'of both objectives. Native trained-head performance remains distinct from auxiliary decoders.', '', '## Reproducibility and scope', '',
              'Every planned condition, mode, seed, metric, uncertainty interval, null calibration, raw shift, calibration norm, and source hash is exported. '
              'The original normalized size-by-objective result and the previous pilot/confirmation remain separate historical context. '
              'The S0 support experiment tests training geometry in one partition and does not establish generality across scene splits. '
              'The full fixed-weight sweep is retained separately; exact relative-support recovery is a model-geometry check, not biological validation.', '']
    (output/'FINDINGS.md').write_text('\n'.join(lines))
    with (output/'network_measurements.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['condition','partition','patch_size','dilation','seed','mode','metric','value','defined'])
        for row in artifact['per_network']:
            for metric,value in row['metrics'].items():
                writer.writerow([row[k] for k in ['condition','partition','patch_size','dilation','seed','mode']]+[metric,value,finite(value)])
    with (output/'planned_contrasts.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['family','contrast','mean','ci95_low','ci95_high','median','n','positive','negative','ties','sign_p','holm_p'])
        for family in ['primary_family','control_family','support_family']:
            for row in artifact['inference'][family]:
                s,t=row['summary'],row['sign_test'];ci=s['ci95'] or [None,None]
                writer.writerow([family,row['id'],s['mean'],*ci,s['median'],s['n'],t['n_positive'],t['n_negative'],t['n_ties'],t['two_sided_p'],t['holm_p']])


def analyze(run,protocol,sweep_rows,sweep_summary,output):
    run,protocol,sweep_rows,sweep_summary,output=[Path(p).resolve() for p in (run,protocol,sweep_rows,sweep_summary,output)]
    if output==run or any(output.glob('*')):
        raise FileExistsError('Use a new empty analysis directory; prior results are never overwritten')
    hashes={}
    design=read_json(protocol,hashes)
    plan=plan_from_protocol(design)
    native=verify_sources(run,protocol,design,plan,hashes)
    sweep,swsummary=load_sweep(sweep_rows,sweep_summary,run,protocol,plan,native,hashes)
    initialization=initialization_invariance(sweep,plan)
    native_metrics={key:extract(row,.15) for key,row in native.items()}
    tests=infer(native_metrics,sweep,plan)
    measurements,per_network,curves=summarize_all(native,sweep,plan)
    diagnostics=prediction_diagnostics(run,protocol,plan,hashes)
    historical=historical_context(design,hashes)
    hashes[str(Path(__file__).resolve())]=sha256(__file__)
    artifact=dict(study=design['study'],status='complete',generated_at_utc=datetime.now(timezone.utc).isoformat(),
                  protocol_status=design['status'],configurations=150,records=600,seeds=SEEDS,modes=list(MODES),
                  partitions=design['partitions'],conditions=plan['conditions'],reference_gray_lms=plan['reference_gray'],
                  inference=tests,measurements=measurements,per_network=per_network,curves=curves,
                  prediction_diagnostics=diagnostics,historical_context=historical,initialization_invariance=initialization,
                  scientific_limits=dict(independent_unit='Paired network seed within each fixed partition',
                                         partitions='Four overlapping related sensitivity analyses, never pooled as independent data',
                                         bootstrap_draws=10000,bootstrap_seed=20261204,
                                         primary_family_size=16,control_family_size=12,support_family_size=4,
                                         calibration='Main contrasts use one common reference gray; native-gray outputs are separate',
                                         missing='Nulls retained; paired common-valid seeds per contrast; no performance filtering',
                                         historical='No pooling or replacement of original/pilot/fresh-confirmation results'),
                  provenance=dict(run=str(run),protocol=str(protocol),source_files_sha256=hashes,
                                  native_compatibility=swsummary['native_compatibility'],sweep_rows=13200,networks=600))
    output.mkdir(parents=True,exist_ok=True)
    (output/'summary.json').write_text(json.dumps(artifact,indent=2,allow_nan=False)+'\n')
    write_outputs(artifact,output)
    draw_figures(artifact,output)
    files={p.name:sha256(p) for p in sorted(output.iterdir()) if p.is_file()}
    (output/'manifest.json').write_text(json.dumps(dict(files=files,protocol_sha256=sha256(protocol),analysis_script_sha256=sha256(__file__)),indent=2)+'\n')
    return artifact


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ['run','protocol','sweep-rows','sweep-summary','output']:
        parser.add_argument('--'+name,required=True,type=Path)
    args=parser.parse_args()
    artifact=analyze(args.run,args.protocol,args.sweep_rows,args.sweep_summary,args.output)
    print(json.dumps(dict(status=artifact['status'],records=artifact['records'],configurations=artifact['configurations'],output=str(args.output.resolve()))))


if __name__=='__main__':
    main()
