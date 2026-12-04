#!/usr/bin/env python3
"""Analyze every predeclared module of the complete 1,180-job mechanism study.

Related scene partitions remain separate. Historical cohorts never enter tests.
Undefined calibrations retain null values and their planned multiplicity slots.
"""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '2'
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'color_mechanism_mpl'))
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

SEEDS = list(range(60, 80))
DIAGNOSTIC_SEEDS = list(range(60, 70))
SPLITS = ['S0', 'S1', 'S2', 'S3']
SIZES = [9, 15, 21, 27, 45]
BOOTSTRAP_SEED = 20261205
DRAWS = 10000
GEOMETRIES = [(s, 1) for s in (9, 15, 21, 27, 45, 63, 81)] + [(27,3),(45,5),(63,7),(81,9)]


def cond(partition, size, dilation=1):
    return f'{partition}_p{size}_d{dilation}'


def robust_summary(values, seeds, draws=DRAWS, bootstrap_seed=BOOTSTRAP_SEED):
    out = summarize(values, seeds, draws, bootstrap_seed)
    vector = np.asarray([values[s] for s in out['valid_seeds']], dtype=float)
    out.update(median=None, median_ci95=None, minimum=None, maximum=None, negative_count=0)
    if len(vector):
        out.update(median=float(np.median(vector)), minimum=float(vector.min()), maximum=float(vector.max()),
                   negative_count=int((vector < 0).sum()))
    if len(vector) > 1:
        rng = np.random.default_rng(bootstrap_seed)
        sample = vector[rng.integers(len(vector), size=(draws, len(vector)))]
        out['median_ci95'] = np.quantile(np.median(sample, axis=1), [.025,.975]).tolist()
    return out


def make_analysis_plan(design):
    """Return concrete condition-level linear contrasts before observing outcomes."""
    families = []
    def family(name, purpose):
        row = dict(id=name, purpose=purpose, contrasts=[])
        families.append(row)
        return row['contrasts']
    def term(coefficient, condition, metric, mode='classify'):
        return dict(coefficient=coefficient, condition=condition, mode=mode, metric=metric)
    def add(rows, ident, partition, label, terms, seeds=SEEDS, direction='unspecified'):
        rows.append(dict(id=ident, partition=partition, label=label, terms=terms,
                         seeds=seeds, expected_direction=direction))
    primary = family('primary', 'Training size and relative support: classifier functional response and amplitude-based weight count.')
    support27 = family('support27', 'Support dependence at 27 pixels, separately from the primary 45-pixel test.')
    controls = family('controls', 'Classifier training-size change relative to each control objective.')
    normalized = family('normalized', 'New 9-to-45 normalized objective interaction; distinct from the historical 9-to-27 primary.')
    for partition in SPLITS:
        c9,c45,c45d = cond(partition,9),cond(partition,45),cond(partition,45,5)
        for ident, metric, hi, lo, direction in [
            ('P1','common9_local_BY',c45,c9,'positive'),
            ('P2','amplitude_opponent_count',c45,c9,'negative'),
            ('P3','common9_local_BY',c45d,c45,'negative'),
            ('P4','amplitude_opponent_count',c45d,c45,'positive')]:
            add(primary,f'{partition}/{ident}',partition,f'{hi} − {lo}: {metric}',
                [term(1,hi,metric),term(-1,lo,metric)],direction=direction)
        for metric in ('common9_local_BY','amplitude_opponent_count'):
            add(support27,f'{partition}/support27/{metric}',partition,f'27/d3 − 27/d1: {metric}',
                [term(1,cond(partition,27,3),metric),term(-1,cond(partition,27),metric)])
        for control in ('untrained','regress','shuffled'):
            add(controls,f'{partition}/classify_minus_{control}',partition,
                f'Common-9 training change (45−9), classifier minus {control}',
                [term(1,c45,'common9_local_BY'),term(-1,c9,'common9_local_BY'),
                 term(-1,c45,'common9_local_BY',control),term(1,c9,'common9_local_BY',control)])
        metric='normalized_threshold_fraction'
        add(normalized,f'{partition}/normalized_objective_interaction',partition,
            '(Classifier−regressor normalized fraction at 45) − (classifier−regressor at 9)',
            [term(1,c45,metric),term(-1,c45,metric,'regress'),term(-1,c9,metric),term(1,c9,metric,'regress')])
    factorial = family('factorial_two_way', 'Support×padding and support×noise, equally marginalized over the other factor within seed.')
    third = family('factorial_three_way', 'Secondary support×padding×noise interactions.')
    lookup = {(r['partition'],r['patch_size'],r['dilation'],r['padding_mode'],r['noise']):r['condition']
              for r in design['factorial_cells']}
    for partition in ('S0','S2'):
        for size in (27,45):
            for metric in ('common9_local_BY','amplitude_opponent_count'):
                for interaction in ('padding','noise','padding_noise'):
                    terms=[]
                    for dilation in (1,size//9):
                        for padding in ('zeros','replicate'):
                            for noise in ('iid','coarse'):
                                coefficient = 1 if dilation!=1 else -1
                                if 'padding' in interaction: coefficient *= 1 if padding=='replicate' else -1
                                if 'noise' in interaction: coefficient *= 1 if noise=='coarse' else -1
                                if interaction != 'padding_noise': coefficient *= .5
                                terms.append(term(coefficient,lookup[(partition,size,dilation,padding,noise)],metric))
                    add(third if interaction=='padding_noise' else factorial,
                        f'{partition}/p{size}/support_x_{interaction}/{metric}',partition,
                        f'At {size}: support × {interaction}, {metric}',terms,DIAGNOSTIC_SEEDS)
    readout = family('readout', 'Change in global-minus-local common-9 BY response caused by training with an alternative readout.')
    cue = family('reference_cue', 'Neutral-reference versus standard training: trained regressor performance, all seeds.')
    convergence = family('convergence', 'Fixed 320- versus 80-epoch budget: trained regressor performance, all seeds.')
    for partition in ('S0','S2'):
        for size in SIZES:
            base=cond(partition,size)
            for alternative in ('center_only','learned_b'):
                other=f'{base}_readout_{alternative}'
                terms=[term(1,other,'common9_global_BY'),term(-1,other,'common9_local_BY'),
                       term(-1,base,'common9_global_BY'),term(1,base,'common9_local_BY')]
                add(readout,f'{partition}/p{size}/{alternative}_readout',partition,
                    f'{alternative}−base, global−local common9 BY at training size {size}',terms,DIAGNOSTIC_SEEDS)
        for size in (9,27,45):
            base=cond(partition,size)
            for metric in ('r2','performance_test_rmse_kelvin'):
                add(cue,f'{partition}/p{size}/neutral/{metric}',partition,
                    f'Neutral−standard test {metric}, size {size}',
                    [term(1,base+'_neutral',metric,'regress'),term(-1,base,metric,'regress')],DIAGNOSTIC_SEEDS)
    for partition in SPLITS:
        for size in (9,27,45):
            base=cond(partition,size)
            for metric in ('r2','performance_test_rmse_kelvin'):
                add(convergence,f'{partition}/p{size}/epochs320/{metric}',partition,
                    f'320−80 epochs test {metric}, size {size}',
                    [term(1,base+'_epochs320',metric,'regress'),term(-1,base,metric,'regress')],DIAGNOSTIC_SEEDS)
    for row in families: row['family_size']=len(row['contrasts'])
    return dict(version=1,bootstrap_draws=DRAWS,bootstrap_seed=BOOTSTRAP_SEED,
                test='two-sided exact paired sign test',adjustment='Holm within each explicitly separate family',
                experimental_unit='Paired training seed within partition; related partitions are never pooled.',
                missingness='A contrast uses only seeds finite for every operand; zero differences are ties. Undefined tests retain family slots.',
                selection='All completed outcomes retained, including negative R², extreme predictions, and null calibration.',
                historical_primary='Original 30-seed 9-to-27 normalized interaction remains historical and separate; never replaced or pooled.',
                functional_diagnostic='Descriptive strict signed uniform cone responses: L*M<0 or S*(L+M)<0, without amplitude threshold; this is not a double-opponent cell classification. All spatial-frequency responses retained; no selected-frequency hypothesis test.',
                families=families,
                descriptive_modules=['all modes and conditions','common-gray cross-geometry','fixed-canvas target/support',
                    'outer extent','functional opponent fields','learning curves','native-gray parity',
                    'raw shift and calibration','regression prediction tails','same-seed initialization checks'])


def validate_plan(design):
    import importlib.util
    spec=importlib.util.spec_from_file_location('mechanism_builder',Path(__file__).with_name('builder.py'))
    builder=importlib.util.module_from_spec(spec); spec.loader.exec_module(builder)
    expected=builder.make_design()
    for key in ('conditions','counts','factorial_cells'):
        if design[key] != expected[key]: raise ValueError(f'Frozen design changed: {key}')
    for partition in SPLITS:
        if any(design['partitions'][partition][role]!=expected['partitions'][partition][role]
               for role in ('train','validation','test')): raise ValueError('Partition membership changed')
    plan=make_analysis_plan(design)
    if design.get('analysis') != plan: raise ValueError('Protocol analysis plan differs from predeclared contrasts')
    return plan


def infer(measurements, plan):
    results={}
    for family in plan['families']:
        rows=[]
        for spec in family['contrasts']:
            seeds=spec['seeds']; terms=[]
            for term in spec['terms']:
                source=measurements[f"{term['condition']}/{term['mode']}"]['metrics'][term['metric']]['values_by_seed']
                terms.append((term['coefficient'],{s:source[str(s)] for s in seeds}))
            row=paired_linear_contrast(spec['id'],spec['label'],terms,seeds,
                plan['bootstrap_draws'],plan['bootstrap_seed'],spec['expected_direction'])
            row['summary']=robust_summary({int(s):v for s,v in row['summary']['values_by_seed'].items()},seeds)
            row.update(partition=spec['partition'],terms=spec['terms'])
            mean=row['summary']['mean']; sign=row['sign_test']
            row['mean_direction']=None if mean is None else ('positive' if mean>0 else 'negative' if mean<0 else 'zero')
            row['sign_balance_direction']=None if sign['two_sided_p'] is None else ('positive' if sign['n_positive']>sign['n_negative'] else 'negative' if sign['n_negative']>sign['n_positive'] else 'tie')
            rows.append(row)
        holm_family(rows)
        results[family['id']]=dict(purpose=family['purpose'],family_size=family['family_size'],contrasts=rows)
    return results

def verify_sources(run, protocol, design, hashes):
    runtime=Path(__file__).resolve().parents[2]
    freeze=read_json(run/'freeze.json',hashes)
    if freeze['files'].get(str(protocol))!=sha256(protocol): raise ValueError('Frozen protocol changed')
    required={str(Path(__file__).resolve()),str(runtime/'reproducibility/scale_mechanism/analysis_plan.json')}
    if not required.issubset(freeze['files']): raise ValueError('Analyzer and declaration must be frozen before training')
    for name,checksum in freeze['files'].items():
        if sha256(name)!=checksum: raise ValueError(f'Frozen file changed: {name}')
        hashes[name]=checksum
    audit=read_json(run/'completion_audit.json',hashes)
    if (audit.get('status')!='passed' or audit.get('protocol_sha256')!=sha256(protocol) or
        [audit.get(k) for k in ('completed_jobs','model_json_records','model_checkpoints')]!=[1180,4480,4480]):
        raise ValueError('Passing complete 1180-job / 4480-model audit required')
    conditions={r['condition']:r for r in design['conditions']}
    expected_jobs={f'E1_{c}_s{s:02d}' for c,a in conditions.items() for s in a['seeds']}
    if {p.stem for p in (run/'configs').glob('*.json')} != expected_jobs: raise ValueError('Unexpected job cohort')
    native={}
    for c,arm in conditions.items():
        for seed in arm['seeds']:
            ident=f'E1_{c}_s{seed:02d}';folder=run/'jobs'/ident
            config=read_json(run/'configs'/f'{ident}.json',hashes)
            for key in ('patch_size','dilation','epochs','models','noise'):
                if config[key]!=arm[key]: raise ValueError('Configuration differs from design')
            for key,default in [('padding_mode','zeros'),('readout','base'),('surround_mode','standard')]:
                if config.get(key,default)!=arm[key]: raise ValueError('Auxiliary configuration mismatch')
            if config['seed']!=seed or config['condition']!=c: raise ValueError('Configuration identity mismatch')
            done=read_json(folder/'done.json',hashes)
            if done['status']!='complete' or done['models']!=arm['models'] or done['config_sha256']!=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest():
                raise ValueError('Job completion mismatch')
            for mode in arm['models']:
                path=folder/f'{mode}.json';row=read_json(path,hashes)
                checkpoint=folder/f'{mode}.pt';hashes[str(checkpoint)]=sha256(checkpoint)
                for p in (path,checkpoint):
                    if audit['source_files_sha256'].get(str(p))!=hashes[str(p)]: raise ValueError('Native model changed since audit')
                if row['config']!=config or row['seed']!=seed or row['mode']!=mode: raise ValueError('Native identity mismatch')
                native[(c,seed,mode)]=row
    if len(native)!=4480: raise ValueError('Model cohort incomplete')
    return native,audit


def probe_key(row):
    return (row['source_condition'],row['seed'],row['mode'],row['family'],row['patch_size'],
            row['target_size'],row['dilation'],row['padding_mode'],row['axis'])


def read_jsonl(path, hashes):
    hashes[str(path.resolve())]=sha256(path)
    with path.open() as stream:
        for line in stream:
            if line.strip(): yield json.loads(line)


def require_finite_metrics(metrics):
    for scope,block in metrics.items():
        if block is None: continue
        if block['normalized_shift'] is not None and not finite(block['normalized_shift']):
            raise ValueError('Undefined calibration must be null, never NaN or infinity')
        for key in ('raw_signed_projection','calibration_squared_norm'):
            if not finite(block[key]): raise ValueError('Raw calibration metric is nonfinite')
        for key in ('raw_delta','calibration_slope'):
            if not all(finite(x) for x in block[key]): raise ValueError('Raw vector is nonfinite')
        if block['calibration_squared_norm']<0: raise ValueError('Negative squared calibration norm')


BOOTSTRAP_METRICS={'common9_local_BY','common9_global_BY','reference_gray_native_local_BY','amplitude_opponent_count',
    'normalized_threshold_fraction','continuous_D','chromatic_amplitude','normalized_chromatic_energy',
    'accuracy','r2','performance_test_rmse_kelvin','learned_b'}

def extract_measurements(native, induction, design):
    arms={r['condition']:r for r in design['conditions']}
    networks=[];by_group=defaultdict(dict)
    for (c,seed,mode),row in native.items():
        arm=arms[c];metrics=extract(row,.15)
        for field in ('local_BY','local_RG','global_BY','global_RG'):
            metrics['production_native_gray_'+field]=metrics.pop(field)
        for prefix,p,d in [('common9',9,1),('reference_gray_native',arm['patch_size'],arm['dilation'])]:
            for axis in ('BY','RG'):
                key=(c,seed,mode,'cross_geometry',p,p//3,d,arm['padding_mode'],axis)
                probe=induction[key]
                for scope,short in [('local_target','local'),('global_representation','global'),
                                    ('local_boundary','boundary'),('local_interior','interior'),('output_logits','output')]:
                    block=probe['metrics'].get(scope)
                    metrics[f'{prefix}_{short}_{axis}']=None if block is None else block['normalized_shift']
                    for field in ('raw_signed_projection','calibration_squared_norm','raw_shift_l2'):
                        metrics[f'{prefix}_{short}_{axis}_{field}']=None if block is None else (
                            float(np.linalg.norm(block['raw_delta'])) if field=='raw_shift_l2' else block[field])
        metrics['learned_b']=row.get('learned_or_fixed_b',probe.get('learned_b'))
        for part in ('train','validation','test','illuminant_extrapolation'):
            for field in ('r2','rmse_kelvin','accuracy'):
                metrics[f'performance_{part}_{field}']=row['performance'].get(part,{}).get(field)
        decode=row.get('decodability',{}).get('rows',[])
        for point in decode:
            for metric in ('test_classification_accuracy','test_illuminant_r2','test_illuminant_rmse',
                           'constant_train_mean_test_rmse','majority_train_class_test_accuracy'):
                metrics[f"decoder_noise{point['sensor_noise']}_{metric}"]=point.get(metric)
        curve=row.get('learning_curve',[])
        metrics['training_final_loss']=curve[-1]['loss'] if curve else None
        metrics['training_last20_mean_loss']=float(np.mean([v['loss'] for v in curve[-20:]])) if curve else None
        record=dict(condition=c,partition=arm['partition'],family=arm['family'],seed=seed,mode=mode,
                    patch_size=arm['patch_size'],dilation=arm['dilation'],metrics=metrics)
        networks.append(record);by_group[(c,mode)][seed]=metrics
    measurements={}
    for (c,mode),rows in by_group.items():
        seeds=arms[c]['seeds'];keys=sorted({k for row in rows.values() for k in row})
        measurements[f'{c}/{mode}']=dict(**arms[c],mode=mode,
            metrics={k:(robust_summary if k in BOOTSTRAP_METRICS else descriptive_summary)({s:rows[s].get(k) for s in seeds},seeds) for k in keys})
    curves={}
    metrics=['common9_local_BY','reference_gray_native_local_BY','amplitude_opponent_count',
             'chromatic_amplitude','normalized_threshold_fraction','continuous_D','accuracy','r2']
    for partition in SPLITS:
        for mode in MODES:
            for metric in metrics:
                if (metric=='r2' and mode!='regress') or (metric=='accuracy' and mode=='regress'): continue
                source={p:measurements[f'{cond(partition,p)}/{mode}']['metrics'][metric]['values_by_seed'] for p in SIZES}
                valid=[s for s in SEEDS if all(finite(source[p][str(s)]) for p in SIZES)]
                curves[f'{partition}/{mode}/{metric}']=dict(partition=partition,mode=mode,metric=metric,
                    sizes=SIZES,n_common=len(valid),common_valid_seeds=valid,
                    per_size={str(p):robust_summary({s:source[p][str(s)] if s in valid else None for s in SEEDS},SEEDS) for p in SIZES})
    return measurements,networks,curves


def summarize_probe_groups(induction, arms):
    groups=defaultdict(dict)
    for row in induction.values():
        c=row['source_condition'];mode=row['mode'];seed=row['seed']
        geometry={k:row[k] for k in ('family','patch_size','target_size','dilation','padding_mode','axis')}
        for scope,block in row['metrics'].items():
            if block is None: continue
            for metric in ('normalized_shift','raw_signed_projection','calibration_squared_norm','raw_shift_l2'):
                key=(c,mode,tuple(geometry.values()),scope,metric)
                groups[key][seed]=float(np.linalg.norm(block['raw_delta'])) if metric=='raw_shift_l2' else block[metric]
    result=[]
    for (c,mode,geo,scope,metric),values in groups.items():
        # Fixed-canvas and functional diagnostic subsets use ten prespecified seeds.
        seeds=arms[c]['seeds'] if geo[0]=='cross_geometry' else DIAGNOSTIC_SEEDS
        if set(values)!=set(seeds): raise ValueError('Probe summary missing planned seeds')
        result.append(dict(condition=c,partition=arms[c]['partition'],mode=mode,
            **dict(zip(('family','patch_size','target_size','dilation','padding_mode','axis'),geo)),
            scope=scope,metric=metric,summary=descriptive_summary(values,seeds)))
    return result


def initialization_invariance(induction,arms):
    maximum=0.;checks=0
    for seed in SEEDS:
        for axis in ('BY','RG'):
            baseline=induction[(cond('S0',9),seed,'untrained','cross_geometry',9,3,1,'zeros',axis)]['metrics']['local_target']
            for c,arm in arms.items():
                if seed not in arm['seeds'] or 'untrained' not in arm['models']: continue
                current=induction[(c,seed,'untrained','cross_geometry',9,3,1,arm['padding_mode'],axis)]['metrics']['local_target']
                for field in ('normalized_shift','raw_signed_projection','calibration_squared_norm'):
                    a,b=baseline[field],current[field]
                    if (a is None)!=(b is None): raise ValueError('Initialization calibration validity differs')
                    if a is not None:
                        maximum=max(maximum,abs(a-b))
                        if not np.isclose(a,b,atol=1e-6,rtol=1e-5): raise ValueError('Common9 local initialization differs across conditions')
                    checks+=1
    return dict(status='passed',checks=checks,max_absolute_difference=maximum,
                interpretation='Numerical common9 local body check; global readouts may differ by design.')


def prediction_diagnostics(run,protocol,arms,hashes,native):
    path=run/'regression_prediction_audit.json';audit=read_json(path,hashes)
    if audit.get('status')!='passed' or audit.get('model_count')!=1180 or audit.get('protocol_sha256')!=sha256(protocol):
        raise ValueError('Complete 1180-regressor prediction audit required')
    for name,checksum in audit['source_files_sha256'].items():
        if sha256(name)!=checksum: raise ValueError('Prediction audit source changed')
        hashes[name]=checksum
    required={str(run/'jobs'/f'E1_{c}_s{s:02d}'/f'regress.{ext}') for c,arm in arms.items()
              for s in arm['seeds'] for ext in ('json','pt')}
    if not required.issubset(audit['source_files_sha256']): raise ValueError('Prediction audit source coverage incomplete')
    path=Path(audit['per_trial_predictions']).resolve()
    if sha256(path)!=audit['per_trial_predictions_sha256']: raise ValueError('Per-trial predictions changed')
    hashes[str(path)]=sha256(path)
    expected={(c,s) for c,arm in arms.items() for s in arm['seeds']};index={}
    for row in audit['rows']:
        key=(row['condition'],row['seed'])
        if key not in expected or key in index or not row['all_finite'] or row['n_test']!=1000:
            raise ValueError('Invalid prediction cohort')
        if row['recorded_metrics']!=native[(*key,'regress')]['performance']['test']:
            raise ValueError('Prediction/native metrics differ')
        index[key]=row
    if set(index)!=expected: raise ValueError('Prediction diagnostics omit a regressor')
    summary={}
    for c,arm in arms.items():
        seeds=arm['seeds']
        summary[c]={key+'_fraction':robust_summary({s:index[(c,s)][key]/1000 for s in seeds},seeds)
                    for key in ('predictions_below_zero','predictions_below_3000','predictions_above_25000')}
        summary[c].update(n_models_with_negative_r2=sum(index[(c,s)]['recorded_metrics']['r2']<0 for s in seeds),
                          n_models_with_negative_predictions=sum(index[(c,s)]['predictions_below_zero']>0 for s in seeds),
                          max_metric_parity_error=max(v for s in seeds for v in index[(c,s)]['absolute_metric_differences'].values()))
    return dict(status='passed',model_count=1180,per_condition=summary,
        interpretation='No clipping, exclusions, or causal diagnosis of optimization failure from negative predictions alone.')

def diagnostic_selected(c,mode,seed,arms):
    arm=arms[c]
    return (arm['family']=='core' and arm['partition'] in ('S0','S2') and arm['patch_size'] in (9,27,45)
            and mode in ('classify','untrained') and seed in DIAGNOSTIC_SEEDS)


def planned_geometries(arm,diagnostic=False):
    base=GEOMETRIES if arm['family'] in ('core','support') else sorted({(9,1),(arm['patch_size'],arm['dilation'])})
    result=[('cross_geometry',p,p//3,d) for p,d in base]
    if diagnostic:
        result += [('fixed_canvas',81,t,d) for t in (3,5,7,9,15,21) for d in (1,3,5)]
        result += [('outer_extent',p,9,d) for p in (27,45) for d in (1,3,5)]
    return result


def functional_identity(row):
    return (row['source_condition'],row['seed'],row['mode'],row['axis'],row['pattern'],
            row['orientation_degrees'],row['cycles_per_canvas'],row['phase_degrees'])


def load_probes(directory,run,protocol,design,native,hashes):
    summary=read_json(directory/'summary.json',hashes)
    arms={r['condition']:r for r in design['conditions']}
    gray=design['probes']['reference_gray_lms']
    if summary.get('status')!='complete' or summary.get('protocol_sha256')!=sha256(protocol) or summary.get('source_run')!=str(run):
        raise ValueError('Probe provenance does not match complete frozen run')
    if summary.get('reference_gray_lms')!=gray or summary.get('completion_audit',{}).get('status')!='passed':
        raise ValueError('Probe gray or completion audit mismatch')
    expected=set()
    for c,seed,mode in native:
        arm=arms[c]
        for family,p,t,d in planned_geometries(arm,diagnostic_selected(c,mode,seed,arms)):
            for axis in ('BY','RG'): expected.add((c,seed,mode,family,p,t,d,arm['padding_mode'],axis))
    counts=dict(n_models=4480,n_native_rows=8960,n_induction_rows=len(expected),n_diagnostic_models=120,n_functional_rows=13680)
    if summary.get('expected_counts')!=counts or summary.get('actual_counts')!=counts:
        raise ValueError('Probe count declarations do not cover the complete design')
    parity=summary.get('native_compatibility',{})
    if parity.get('passed') is not True or parity.get('checks')!=44800 or parity.get('n_native_rows')!=8960:
        raise ValueError('Complete native-gray parity required')
    for c,s,m in native:
        for ext in ('json','pt'):
            path=run/'jobs'/f'E1_{c}_s{s:02d}'/f'{m}.{ext}'
            if summary['source_hashes'].get(str(path))!=hashes[str(path)]: raise ValueError('Probe source changed since model audit')
    for name,checksum in summary['source_hashes'].items():
        if sha256(name)!=checksum: raise ValueError('Probe source checksum mismatch')
        hashes[name]=checksum
    for name in ('induction.jsonl','native_gray.jsonl','functional.jsonl'):
        record=summary['outputs'][name];path=directory/name
        if Path(record['path']).resolve()!=path.resolve() or sha256(path)!=record['sha256']:
            raise ValueError('Probe row file checksum mismatch')
        hashes[str(path)]=record['sha256']
    def identity(row,common=True):
        key=(row['source_condition'],row['seed'],row['mode'])
        if key not in native: raise ValueError('Probe refers to unplanned model')
        c,s,m=key;arm=arms[c];cp=run/'jobs'/f'E1_{c}_s{s:02d}'/f'{m}.pt'
        if (row['partition'],row['training_patch_size'],row['training_dilation'],row['training_padding_mode'])!=(arm['partition'],arm['patch_size'],arm['dilation'],arm['padding_mode']):
            raise ValueError('Probe training identity mismatch')
        if row['source_checkpoint']!=str(cp) or row['source_checkpoint_sha256']!=hashes[str(cp)]:
            raise ValueError('Probe checkpoint identity mismatch')
        kind='common_original_training_gray' if common else 'native_training_gray'
        expected_gray=gray if common else native[key]['cardinal_axes_reference_lms']
        if row['probe_gray_kind']!=kind or row['probe_gray_lms']!=expected_gray: raise ValueError('Probe reference gray changed')
    induction={}
    for row in read_jsonl(directory/'induction.jsonl',hashes):
        key=probe_key(row)
        if key not in expected or key in induction: raise ValueError('Duplicate or unexpected induction geometry')
        identity(row);require_finite_metrics(row['metrics']);induction[key]=row
    if set(induction)!=expected: raise ValueError('Missing induction model/geometry/axis')
    native_seen=set()
    for row in read_jsonl(directory/'native_gray.jsonl',hashes):
        identity(row,False);key=(row['source_condition'],row['seed'],row['mode'],row['axis'])
        if row['axis'] not in ('BY','RG') or key in native_seen: raise ValueError('Duplicate native parity row')
        arm=arms[row['source_condition']]
        if (row['patch_size'],row['target_size'],row['dilation'],row['padding_mode'])!=(arm['patch_size'],arm['patch_size']//3,arm['dilation'],arm['padding_mode']):
            raise ValueError('Native parity geometry mismatch')
        require_finite_metrics(row['metrics']);native_seen.add(key)
    if len(native_seen)!=8960: raise ValueError('Incomplete native-gray parity rows')
    functional=[];functional_seen=set()
    for row in read_jsonl(directory/'functional.jsonl',hashes):
        identity(row);key=functional_identity(row)
        if key in functional_seen or not diagnostic_selected(row['source_condition'],row['mode'],row['seed'],arms):
            raise ValueError('Unexpected functional diagnostic model or duplicate')
        functional_seen.add(key);functional.append(row)
    # Validate every stimulus within every selected model, not just the row total.
    stimulus_sets=defaultdict(set)
    for key in functional_seen: stimulus_sets[key[:3]].add(key[3:])
    if len(functional)!=13680 or len(stimulus_sets)!=120 or any(len(s)!=114 for s in stimulus_sets.values()):
        raise ValueError('Incomplete functional cohort')
    if any(s!=next(iter(stimulus_sets.values())) for s in stimulus_sets.values()):
        raise ValueError('Functional stimuli differ across models')
    return induction,functional,summary


def descriptive_summary(values,seeds):
    """No resampling for the large exploratory response grid; exact ranges retained."""
    valid=[s for s in seeds if finite(values.get(s))]
    vector=np.asarray([values[s] for s in valid],float)
    return dict(n=len(valid),n_total=len(seeds),valid_seeds=valid,undefined_seeds=[s for s in seeds if s not in valid],
        mean=float(vector.mean()) if len(vector) else None,median=float(np.median(vector)) if len(vector) else None,
        minimum=float(vector.min()) if len(vector) else None,maximum=float(vector.max()) if len(vector) else None,
        ci95=None,median_ci95=None,interval_method='Descriptive grid; no confidence interval or hypothesis scan.',
        values_by_seed={str(s):float(values[s]) if s in valid else None for s in seeds})


def functional_diagnostics(rows,arms):
    groups=defaultdict(dict);uniform=defaultdict(dict);network=[]
    for row in rows:
        c,s,m=row['source_condition'],row['seed'],row['mode']
        stimulus=tuple(row[k] for k in ('axis','pattern','orientation_degrees','cycles_per_canvas','phase_degrees'))
        for layer,block in row['metrics'].items():
            if layer=='global_representation':
                vector=np.asarray(block['odd_half_difference'],float)
                metrics={'odd_response_l2':float(np.linalg.norm(vector))}
            else:
                vector=np.asarray(block['center_odd_half_difference'],float)
                if not np.isfinite(vector).all(): raise ValueError('Nonfinite functional response')
                metrics={'center_odd_l2':float(np.linalg.norm(vector)),
                         'roi_odd_rms_channel_mean':float(np.mean(block['roi_odd_rms']))}
                if row['pattern']=='uniform': uniform[(c,s,m,layer)][row['axis']]=vector
            for metric,value in metrics.items(): groups[(c,m,stimulus,layer,metric)][s]=value
    for (c,s,m,layer),axes in uniform.items():
        if not {'L','M','S'}.issubset(axes): raise ValueError('Missing individual-cone functional responses')
        l,mm,ss=axes['L'],axes['M'],axes['S']
        rg=l*mm<0;by=ss*(l+mm)<0
        network.append(dict(condition=c,partition=arms[c]['partition'],seed=s,mode=m,layer=layer,
                            units=len(l),LM_sign_opponent_units=int(rg.sum()),S_vs_LM_sign_opponent_units=int(by.sum()),
                            either_sign_opponent_units=int((rg|by).sum()),
                            nonzero_cone_response_units=int(((l!=0)|(mm!=0)|(ss!=0)).sum())))
    summaries=[]
    for (c,m,stimulus,layer,metric),values in groups.items():
        if set(values)!=set(DIAGNOSTIC_SEEDS): raise ValueError('Incomplete functional summary seeds')
        summaries.append(dict(condition=c,partition=arms[c]['partition'],mode=m,
            **dict(zip(('axis','pattern','orientation_degrees','cycles_per_canvas','phase_degrees'),stimulus)),
            layer=layer,metric=metric,summary=descriptive_summary(values,DIAGNOSTIC_SEEDS)))
    countgroups=defaultdict(dict)
    for row in network:
        for metric in ('LM_sign_opponent_units','S_vs_LM_sign_opponent_units','either_sign_opponent_units','nonzero_cone_response_units'):
            countgroups[(row['condition'],row['mode'],row['layer'],metric)][row['seed']]=row[metric]
    countsummary=[dict(condition=c,mode=m,layer=l,metric=k,summary=robust_summary(v,DIAGNOSTIC_SEEDS))
                  for (c,m,l,k),v in countgroups.items()]
    return dict(n_rows=len(rows),response_summaries=summaries,uniform_cone_sign_counts=countsummary,
                per_network_cone_sign_counts=network,
                interpretation='Functional signed cone responses and spatial tuning are model diagnostics. Strict sign antagonism has no amplitude threshold and is not a physiological double-opponent cell classification. Grid outcomes are descriptive; no selected-frequency significance claims.')


def learning_curve_diagnostics(native,arms):
    groups=defaultdict(dict)
    for (c,s,m),row in native.items():
        for point in row.get('learning_curve',[]): groups[(c,m,point['epoch'])][s]=point['loss']
    return [dict(condition=c,mode=m,epoch=e,loss=descriptive_summary(v,arms[c]['seeds']))
            for (c,m,e),v in groups.items()]

def draw_figures(artifact,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
    paths=[]
    def save(fig,name):
        fig.tight_layout(rect=(0,.025,1,1))
        fig.text(.01,.006,'Related scene partitions remain separate; all seeds retained. Bands are paired-seed bootstrap 95% intervals where shown.',fontsize=7)
        for ext in ('pdf','png'):
            path=output/f'{name}.{ext}';fig.savefig(path,dpi=170);paths.append(path.name)
        plt.close(fig)
    def draw(ax,x,stats,label=None):
        mean=np.asarray([r['mean'] if r['mean'] is not None else np.nan for r in stats])
        lo=np.asarray([r['ci95'][0] if r.get('ci95') is not None else np.nan for r in stats])
        hi=np.asarray([r['ci95'][1] if r.get('ci95') is not None else np.nan for r in stats])
        line=ax.plot(x,mean,'o-',label=label,markersize=3)[0];ax.fill_between(x,lo,hi,color=line.get_color(),alpha=.13)
    curves=artifact['size_curves'];measure=artifact['measurements']
    fig,axes=plt.subplots(2,4,figsize=(15,7))
    for j,partition in enumerate(SPLITS):
        for mode in MODES:
            row=curves[f'{partition}/{mode}/common9_local_BY']
            draw(axes[0,j],SIZES,[row['per_size'][str(p)] for p in SIZES],f'{LABELS[mode]} (n={row["n_common"]})')
        for metric,label in [('common9_local_BY','Common9'),('reference_gray_native_local_BY','Native geometry')]:
            row=curves[f'{partition}/classify/{metric}'];draw(axes[1,j],SIZES,[row['per_size'][str(p)] for p in SIZES],f'{label} (n={row["n_common"]})')
        for ax in axes[:,j]: ax.axhline(0,color='gray',lw=.6);ax.set_title(partition);ax.set_xlabel('Training patch width');ax.legend(fontsize=7)
    axes[0,0].set_ylabel('Common-gray local BY shift');axes[1,0].set_ylabel('Classifier local BY shift')
    save(fig,'training_size_and_probe_geometry')
    fig,axes=plt.subplots(2,4,figsize=(15,7))
    for j,partition in enumerate(SPLITS):
        for metric,ax in [('amplitude_opponent_count',axes[0,j]),('normalized_threshold_fraction',axes[1,j])]:
            for mode in ('classify','regress'):
                row=curves[f'{partition}/{mode}/{metric}'];draw(ax,SIZES,[row['per_size'][str(p)] for p in SIZES],LABELS[mode])
            ax.set_title(f'{partition}: {metric.replace("_"," ")}');ax.set_xlabel('Training patch width');ax.legend()
    save(fig,'weight_metrics')
    fig,axes=plt.subplots(2,4,figsize=(15,7))
    for j,partition in enumerate(SPLITS):
        for metric,mode,ax in [('accuracy','classify',axes[0,j]),('r2','regress',axes[1,j])]:
            row=curves[f'{partition}/{mode}/{metric}'];draw(ax,SIZES,[row['per_size'][str(p)] for p in SIZES],f'All seeds n={row["n_common"]}')
            ax.set_title(f'{partition}: {LABELS[mode]} test {metric}');ax.set_xlabel('Training patch width');ax.axhline(0,color='gray',lw=.6);ax.legend(fontsize=7)
    save(fig,'trained_head_performance')
    fig,axes=plt.subplots(2,4,figsize=(15,7))
    for j,partition in enumerate(SPLITS):
        for k,metric in enumerate(('common9_local_BY','amplitude_opponent_count')):
            ax=axes[k,j]
            for dlabel,ds in [('Fixed d=1',(1,1)),('Matched relative support',(3,5))]:
                stats=[measure[f'{cond(partition,p,d)}/classify']['metrics'][metric] for p,d in zip((27,45),ds)]
                draw(ax,[27,45],stats,dlabel)
            ax.set_title(f'{partition}: {metric.replace("_"," ")}');ax.set_xlabel('Training patch width');ax.legend(fontsize=7)
    save(fig,'training_support')
    def paired_auxiliary(ids,metric):
        source={ident:measure[ident]['metrics'][metric]['values_by_seed'] for ident in ids}
        valid=[seed for seed in DIAGNOSTIC_SEEDS if all(finite(v[str(seed)]) for v in source.values())]
        return {ident:robust_summary({seed:values[str(seed)] if seed in valid else None for seed in DIAGNOSTIC_SEEDS},DIAGNOSTIC_SEEDS)
                for ident,values in source.items()},len(valid)
    fig,axes=plt.subplots(3,2,figsize=(12,11))
    for j,partition in enumerate(('S0','S2')):
        ax=axes[0,j]
        allids=[f'{cond(partition,p)}'+('' if r=='base' else '_readout_'+r)+'/classify'
                for p in SIZES for r in ('base','center_only','learned_b')]
        paired,n=paired_auxiliary(allids,'common9_global_BY')
        for readout in ('base','center_only','learned_b'):
            ids=[cond(partition,p)+('' if readout=='base' else '_readout_'+readout) for p in SIZES]
            draw(ax,SIZES,[paired[f'{c}/classify'] for c in ids],f'{readout} (paired n={n}/10)')
        ax.set_title(f'{partition}: readout global BY');ax.legend()
        ax=axes[1,j]
        paired,n=paired_auxiliary([f'{cond(partition,p)}{suffix}/regress' for p in (9,27,45) for suffix in ('','_neutral')],'r2')
        for suffix,label in [('', 'Standard'),('_neutral','Known neutral reference')]:
            draw(ax,[9,27,45],[paired[f'{cond(partition,p)}{suffix}/regress'] for p in (9,27,45)],f'{label} (paired n={n}/10)')
        ax.set_title(f'{partition}: reference-cue test R²');ax.legend()
        ax=axes[2,j]
        paired,n=paired_auxiliary([f'{cond(partition,p)}{suffix}/regress' for p in (9,27,45) for suffix in ('','_epochs320')],'r2')
        for suffix,label in [('', '80 epochs'),('_epochs320','320 epochs')]:
            draw(ax,[9,27,45],[paired[f'{cond(partition,p)}{suffix}/regress'] for p in (9,27,45)],f'{label} (paired n={n}/10)')
        ax.set_title(f'{partition}: fixed-budget test R²');ax.legend()
    for ax in axes.flat: ax.set_xlabel('Training patch width');ax.axhline(0,color='gray',lw=.6)
    save(fig,'readout_reference_convergence')
    # Separate panels expose all factorial interactions, rather than selecting favorable cells.
    fam=artifact['inference']['factorial_two_way']['contrasts']
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    for ax,metric in zip(axes,('common9_local_BY','amplitude_opponent_count')):
        rows=[r for r in fam if r['id'].endswith('/'+metric)];ys=np.arange(len(rows))
        for y,row in zip(ys,rows):
            stat=row['summary'];mean=stat['mean'];ci=stat['ci95']
            if mean is not None: ax.plot(mean,y,'o',color='C0')
            if ci is not None: ax.plot(ci,[y,y],color='C0')
        ax.set_yticks(ys,[r['id'].split('/'+metric)[0] for r in rows],fontsize=8)
        ax.axvline(0,color='gray',lw=.6);ax.set_title(metric.replace('_',' '));ax.set_xlabel('Seed-paired interaction (95% bootstrap interval)')
    save(fig,'factorial_interactions')
    # Fixed canvas: target and support vary independently; outer extent uses target 9.
    grid=artifact['probe_summaries'];fig,axes=plt.subplots(2,3,figsize=(13,8))
    for j,size in enumerate((9,27,45)):
        for i,partition in enumerate(('S0','S2')):
            ax=axes[i,j]
            for dilation in (1,3,5):
                rows=[r for r in grid if r['condition']==cond(partition,size) and r['mode']=='classify'
                      and r['family']=='fixed_canvas' and r['dilation']==dilation and r['axis']=='BY'
                      and r['scope']=='local_target' and r['metric']=='normalized_shift']
                rows.sort(key=lambda r:r['target_size'])
                draw(ax,[r['target_size'] for r in rows],[r['summary'] for r in rows],f'd={dilation}')
            ax.set_title(f'{partition}, training {size}; canvas=81');ax.set_xlabel('Target width');ax.set_ylabel('Local BY shift');ax.legend()
    save(fig,'independent_target_support')
    return paths


def fmt(stat):
    if stat['mean'] is None: return f"undefined; n=0/{stat['n_total']}"
    ci=stat.get('ci95');interval='' if ci is None else f" [{ci[0]:.5g}, {ci[1]:.5g}]"
    return f"{stat['mean']:.5g}{interval}; n={stat['n']}/{stat['n_total']}"


def write_outputs(artifact,output):
    output.mkdir(parents=True,exist_ok=True)
    lines=['# Complete scale-mechanism study', '',
        'All 1,180 configurations and 4,480 model/control records are retained. The four scene partitions are related sensitivity analyses, never independent datasets pooled into one sample. Historical results remain separate.', '',
        'The primary question separates training size, relative support, functional probe geometry, and readout. Amplitude-based weight counts are not physiological cell counts. Original normalized 9-to-27 evidence remains distinct from the new 9-to-45 interaction.', '',
        'Tests are two-sided exact paired sign tests with Holm adjustment within the declared question-specific families. Intervals describe seed-bootstrap means; sign tests assess the balance of nonzero positive and negative paired differences, so their conclusions can differ. Undefined calibrations retain null values and planned family positions.', '']
    contrast_csv=[]
    for family_id,family in artifact['inference'].items():
        lines += [f'## {family_id} (Holm family {family["family_size"]})','',family['purpose'],'',
                  '| Contrast | Mean difference [95% bootstrap CI]; valid seeds | Median | Positive / negative / ties | Holm p |',
                  '|---|---|---:|---|---:|']
        for row in family['contrasts']:
            stat,test=row['summary'],row['sign_test'];p=test['holm_p']
            lines.append(f"| {row['id']} | {fmt(stat)} | {stat['median']} | {test['n_positive']} / {test['n_negative']} / {test['n_ties']} | {p if p is not None else 'undefined'} |")
            contrast_csv.append(dict(family=family_id,id=row['id'],partition=row['partition'],mean=stat['mean'],
                ci_low=None if stat['ci95'] is None else stat['ci95'][0],ci_high=None if stat['ci95'] is None else stat['ci95'][1],
                median=stat['median'],n=stat['n'],n_total=stat['n_total'],n_positive=test['n_positive'],
                n_negative=test['n_negative'],n_ties=test['n_ties'],two_sided_p=test['two_sided_p'],holm_p=p,
                family_size=test['holm_family_size']))
        lines.append('')
    lines += ['## Complete condition outcomes','',
        'Common9 and native-geometry rows below use the common original training gray. Production-native-gray values remain separately labeled in the CSV. No accuracy or regression-quality filter is applied.','',
        '| Condition / mode | Common9 local BY | Native geometry local BY | Amplitude count | Normalized fraction | Test accuracy or R² |',
        '|---|---|---|---|---|---|']
    for ident,row in artifact['measurements'].items():
        m=row['metrics'];perf='r2' if row['mode']=='regress' else 'accuracy'
        lines.append('| '+ident+' | '+' | '.join(fmt(m[k]) for k in ('common9_local_BY','reference_gray_native_local_BY','amplitude_opponent_count','normalized_threshold_fraction',perf))+' |')
    lines += ['','## Regression tails and prediction audit','',
        'All 1,180 regressors are independently reproduced without clipping. Negative R² and negative Kelvin predictions remain in every analysis. Extreme predictions alone do not establish a cause. Trained-head performance and independent linear-decoder scores are separate measurements.','',
        '| Condition | Test R² median [min, max] | Negative-R² models | Models with negative predictions | Negative prediction fraction |',
        '|---|---|---:|---:|---|']
    for c,row in artifact['prediction_diagnostics']['per_condition'].items():
        r=artifact['measurements'][f'{c}/regress']['metrics']['r2']
        lines.append(f"| {c} | {r['median']:.5g} [{r['minimum']:.5g}, {r['maximum']:.5g}] | {row['n_models_with_negative_r2']} | {row['n_models_with_negative_predictions']} | {fmt(row['predictions_below_zero_fraction'])} |")
    lines += ['','## Interpretation limits','',
        'A classifier effect can be consistent with boundary-sensitive learning without identifying a neural mechanism. Padding and noise interactions qualify that interpretation; nonsignificance is not equivalence. Functional cone-sign and spatial-frequency diagnostics do not identify biological double-opponent cells. Fixed-canvas responses distinguish local boundary access from remote-context pooling in this architecture. Native geometry and common9 probes ask different questions.', '',
        'Reference cues change the available information, while additional epochs change the optimization budget. Neither comparison establishes that all forms of regression should behave alike. Readout changes concern representation-level shifts, not evidence of local perceptual filling-in.', '',
        'The original cohorts remain historical context and are not included in these paired tests. Detailed raw/calibration, every functional stimulus, every loss epoch, and all seed-level values are retained in summary.json and source-linked JSONL. Large response grids are descriptive and carry no scanned significance claims.', '']
    (output/'FINDINGS.md').write_text('\n'.join(lines))
    with (output/'planned_contrasts.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(contrast_csv[0]));writer.writeheader();writer.writerows(contrast_csv)
    with (output/'network_measurements.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['condition','partition','family','seed','mode','patch_size','dilation','metric','value'])
        writer.writeheader()
        for record in artifact['per_network']:
            fields={k:v for k,v in record.items() if k!='metrics'}
            for metric,value in record['metrics'].items(): writer.writerow(dict(**fields,metric=metric,value=value))
    artifact['figures']=draw_figures(artifact,output)
    (output/'summary.json').write_text(json.dumps(artifact,indent=2,allow_nan=False)+'\n')


def analyze(run,output,protocol=None,probe_dir=None):
    run,output=Path(run).resolve(),Path(output).resolve()
    protocol=Path(protocol).resolve() if protocol else run/'protocol.json'
    probe_dir=Path(probe_dir).resolve() if probe_dir else run/'probes'
    if output.exists() and any(output.iterdir()): raise FileExistsError('Preserve existing analysis output')
    hashes={};design=read_json(protocol,hashes);plan=validate_plan(design)
    arms={r['condition']:r for r in design['conditions']}
    native,audit=verify_sources(run,protocol,design,hashes)
    induction,functional,probe_summary=load_probes(probe_dir,run,protocol,design,native,hashes)
    measurements,networks,curves=extract_measurements(native,induction,design)
    predictions=prediction_diagnostics(run,protocol,arms,hashes,native)
    historical=[]
    for name in design.get('inputs',{}).get('historical_summary_paths',[]):
        obj=read_json(name,hashes)
        historical.append(dict(path=str(Path(name).resolve()),sha256=hashes[str(Path(name).resolve())],
            status=obj.get('status'),study=obj.get('study'),seeds=obj.get('seeds'),
            original_primary_comparison=obj.get('original_primary_comparison'),
            interpretation='Reference only; no historical seed or outcome enters this analysis.'))
    artifact=dict(status='complete',study=design['study'],created_at_utc=datetime.now(timezone.utc).isoformat(),
        source_run=str(run),protocol_sha256=sha256(protocol),counts=design['counts'],analysis_plan=plan,
        conditions=design['conditions'],inference=infer(measurements,plan),measurements=measurements,
        per_network=networks,size_curves=curves,prediction_diagnostics=predictions,
        initialization_invariance=initialization_invariance(induction,arms),
        probe_summaries=summarize_probe_groups(induction,arms),
        functional_diagnostics=functional_diagnostics(functional,arms),
        learning_curve_diagnostics=learning_curve_diagnostics(native,arms),
        completion_audit=dict(status=audit['status'],completed_jobs=audit['completed_jobs'],model_json_records=audit['model_json_records']),
        probe_audit=probe_summary,historical_context=historical)
    write_outputs(artifact,output)
    manifest=dict(status='complete',source_sha256=hashes,
        output_sha256={str(p):sha256(p) for p in output.iterdir() if p.is_file()},
        no_outcome_exclusions=True,no_historical_pooling=True)
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    return artifact


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path);parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--protocol',type=Path);parser.add_argument('--probe-dir',type=Path)
    args=parser.parse_args();artifact=analyze(args.run,args.output,args.protocol,args.probe_dir)
    print(json.dumps(dict(status=artifact['status'],counts=artifact['counts'],families={k:v['family_size'] for k,v in artifact['inference'].items()})))


if __name__=='__main__': main()
