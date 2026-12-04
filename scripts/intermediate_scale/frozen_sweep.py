"""Prospectively specified CPU sweeps of saved classifiers across spatial scales.

No training or checkpoint modification. The four numerical probe functions below
are copied verbatim from run_scale_diagnostics.py; an AST check enforces parity.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '2'
os.environ.update(CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
                  DEVICE='cpu', FORCE_CPU='1', REVISION_THREADS='2', PYTORCH_ENABLE_MPS_FALLBACK='0')
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch

SOURCES = ('p9_baseline', 'p27_fixed', 'p27_dilated')
GEOMETRIES = ((9, 1), (15, 1), (27, 1), (27, 3))
MULTI_GEOMETRIES = ((9, 1), (15, 1), (21, 1), (27, 1), (45, 1), (63, 1), (81, 1),
                    (27, 3), (45, 5), (63, 7), (81, 9))
MULTI_NEW_CONDITIONS = {'15': 'p15_fixed', '21': 'p21_fixed', '45': 'p45_fixed'}
SEEDS = tuple(range(30))
AXIS_NAMES = ('BY', 'RG')
SCOPES = ('local_target', 'global_representation', 'output_logits', 'local_interior')
METRICS = ('raw_signed_projection', 'normalized_shift', 'calibration_squared_norm')
amp = .15


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, np.generic):
        return clean(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def save(path, obj):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(clean(obj), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def validate_protocol(protocol, now):
    frozen = datetime.fromisoformat(protocol['frozen_at_utc'].replace('Z', '+00:00'))
    if frozen.tzinfo is None or frozen >= now:
        raise ValueError('Protocol must have a timezone-aware freeze time before execution.')
    scope = protocol['frozen_sweep']
    multi = protocol.get('study') == 'multi_size_center_surround_pilot'
    if protocol.get('study') not in ('multi_size_center_surround_pilot', 'intermediate_center_surround_scale'):
        raise ValueError('Unrecognized frozen study; refusing to infer a new scope.')
    geometries = MULTI_GEOMETRIES if multi else GEOMETRIES
    expected = dict(source_conditions=list(SOURCES), seeds=list(SEEDS),
                    probe_geometries=[list(g) for g in geometries], axes=list(AXIS_NAMES),
                    contrast_amplitude=.15, bootstrap_draws=10000,
                    bootstrap_seed=20261202)
    if multi:
        expected['new_conditions'] = MULTI_NEW_CONDITIONS
        expected['new_seeds'] = list(range(10))
        expected['analysis_sizes'] = [9, 15, 21, 27, 45, 63, 81]
        if protocol['training']['patch_sizes'] != [15, 21, 45] or protocol['training']['seeds'] != list(range(10)):
            raise ValueError('Pilot requires exactly sizes15/21/45 and seeds0–9; no partial new cohorts.')
        new_conditions, new_seeds = MULTI_NEW_CONDITIONS, tuple(range(10))
    else:
        expected['intermediate_condition'] = 'p15_fixed'
        new_conditions, new_seeds = {'15': 'p15_fixed'}, SEEDS
    for key, value in expected.items():
        if scope.get(key) != value:
            raise ValueError(f'Frozen protocol scope mismatch for {key}: expected {value!r}')
    return dict(geometries=geometries, new_conditions=new_conditions, new_seeds=new_seeds, multi=multi)


def check_probe_parity(legacy_path):
    def functions(path):
        return {n.name: ast.dump(n, include_attributes=False)
                for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)}
    legacy, current = functions(legacy_path), functions(Path(__file__))
    for name in ('altered', 'probe_batch', 'projected', 'probe'):
        if legacy[name] != current[name]:
            raise RuntimeError(f'Numerical function {name} differs from published diagnostics.')


# BEGIN_VERBATIM_LEGACY_PROBES
def altered(net,config,p,d,padding='zeros'):
    cfg=dict(config,patch_size=p,dilation=d)
    new=make_model(cfg,cfg['seed'])
    new.load_state_dict(net.state_dict(),strict=True)
    new.conv1.padding_mode=padding
    return new.eval()

def probe_batch(p,axis):
    # [neutral, target+, target-, uniform+, uniform-, surround+, surround-]
    x=np.broadcast_to(gray[None,:,None,None],(7,3,p,p)).copy()
    c=slice(p//3,2*p//3)
    for sign,i in [(1,1),(-1,2)]: x[i,:,c,c]=(gray*(1+sign*amp*axis))[:,None,None]
    for sign,i in [(1,3),(-1,4)]: x[i]=(gray*(1+sign*amp*axis))[:,None,None]
    for sign,i in [(1,5),(-1,6)]:
        x[i]=(gray*(1+sign*amp*axis))[:,None,None]
        x[i,:,c,c]=gray[:,None,None]
    return torch.tensor(x,dtype=torch.float32)

def projected(delta,slope):
    # Float32 slope matches the production calibration; double dot for reporting.
    delta=np.asarray(delta,dtype=np.float64)
    slope=np.asarray(slope,dtype=np.float64)
    den=float(slope@slope)
    numerator=float(delta@slope)
    return dict(raw_signed_projection=numerator,
                normalized_shift=numerator/den if den>1e-14 else None,
                calibration_squared_norm=den, raw_delta=delta.tolist(),
                calibration_slope=slope.tolist())

def probe(net,axis):
    p=net.geometry.patch_size
    c=net.geometry.center
    x=probe_batch(p,axis)
    f=net.features(x).numpy()
    h=net.representation(x).numpy()
    logit=net(x).numpy()
    fslope=(f[3,:,p//2,p//2]-f[4,:,p//2,p//2])/(2*amp)
    hslope=(h[1]-h[2])/(2*amp)
    lslope=(logit[1]-logit[2])/(2*amp)
    delta=(f[5]-f[6])/2
    local=projected(delta[:,c,c].mean((1,2)),fslope)
    global_=projected((h[5]-h[6])/2,hslope)
    logits=projected((logit[5]-logit[6])/2,lslope)
    radius=net.dilation
    interior=slice(c.start+radius,c.stop-radius)
    inner=projected(delta[:,interior,interior].mean((1,2)),fslope) if interior.stop>interior.start else None
    return dict(local_target=local,global_representation=global_,output_logits=logits,local_interior=inner)
# END_VERBATIM_LEGACY_PROBES


def finite(value):
    return value is not None and np.isfinite(value)


def summarize(values):
    valid = np.asarray([float(v) for v in values if finite(v)])
    n = len(valid)
    result = dict(n_planned=len(values), n_valid=n, n_undefined=len(values) - n)
    if n:
        rng = np.random.default_rng(20261202)
        ci = np.percentile(valid[rng.integers(0, n, (10000, n))].mean(1), [2.5, 97.5])
        result.update(mean=float(valid.mean()), median=float(np.median(valid)), ci95=ci.tolist(),
                      min=float(valid.min()), max=float(valid.max()),
                      positive=int((valid > 0).sum()), negative=int((valid < 0).sum()),
                      zero=int((valid == 0).sum()))
    return result


def exact_sign_test(values):
    valid = [v for v in values if finite(v)]
    positive = sum(v > 0 for v in valid)
    negative = sum(v < 0 for v in valid)
    n = positive + negative
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n) if n else 1.
    return dict(test='two-sided exact paired sign test', positive=positive, negative=negative,
                ties=len(valid) - n, n_nonzero=n, p_value=p)


def joint_valid_comparison(values_by_geometry, inference=False, seeds=SEEDS):
    """All trend means and adjacent differences use the same complete seed blocks."""
    if any(set(values) != set(seeds) for values in values_by_geometry.values()):
        raise ValueError('Every geometry must retain all planned seed entries, including undefined values.')
    sizes = sorted(values_by_geometry, key=int)
    if len(sizes) < 3:
        raise ValueError('A size sweep requires at least three planned geometries.')
    valid = [s for s in seeds if all(finite(v[s]) for v in values_by_geometry.values())]
    output = dict(n_planned=len(seeds), planned_seeds=list(seeds), probe_sizes=[int(p) for p in sizes],
                  n_joint_valid=len(valid), valid_seeds=valid,
                  undefined_seeds=[s for s in seeds if s not in valid], means={}, contrasts={})
    for geometry, values in values_by_geometry.items():
        output['means'][geometry] = summarize([values[s] if s in valid else None for s in seeds])
    adjacent = [(f'size{a}_minus{b}', a, b) for b, a in zip(sizes[:-1], sizes[1:])]
    comparisons = adjacent + [(f'size{sizes[-1]}_minus{sizes[0]}', sizes[-1], sizes[0])]
    for label, a, b in comparisons:
        values = [values_by_geometry[a][s] - values_by_geometry[b][s] if s in valid else None
                  for s in seeds]
        output['contrasts'][label] = dict(summary=summarize(values),
                                         per_seed=[dict(seed=s, difference=v) for s, v in zip(seeds, values)])
        if inference and (label, a, b) in adjacent:
            output['contrasts'][label]['sign_test'] = exact_sign_test(values)
    if inference:
        tests = [output['contrasts'][k]['sign_test'] for k, _, _ in adjacent]
        ordered = sorted(tests, key=lambda test: test['p_value'])
        previous = 0.
        for rank, test in enumerate(ordered):
            previous = max(previous, min(1., (len(tests) - rank) * test['p_value']))
            test.update(p_holm_adjacent=previous, family_size=len(tests))
            if len(tests) == 2:
                test['p_holm_two_adjacent'] = previous
        output['inference_scope'] = (f'{len(tests)} adjacent contrasts within this source-condition local-BY curve; '
                                     'descriptive exploration, no across-curve adjustment or biological validation.')
    boundary = lambda p: 1 - ((int(p) // 3 - 2) / (int(p) // 3))**2
    first, last = '9', '27'
    deviations_by_size = {}
    for middle in [p for p in ('15', '21') if p in sizes and first in sizes and last in sizes]:
        weight = (boundary(middle) - boundary(last)) / (boundary(first) - boundary(last))
        deviations = [values_by_geometry[middle][s] - (weight * values_by_geometry[first][s] +
                      (1 - weight) * values_by_geometry[last][s]) if s in valid else None for s in seeds]
        deviations_by_size[middle] = dict(endpoint_sizes=[int(first), int(last)], first_endpoint_weight=weight,
            definition=f'value{middle} minus boundary-fraction interpolation between endpoint sizes',
            summary=summarize(deviations), per_seed=[dict(seed=s, difference=v) for s, v in zip(seeds, deviations)])
    output['boundary_fraction_interpolation_deviations'] = deviations_by_size
    if sizes == ['9', '15', '27']:
        output['boundary_fraction_interpolation_deviation'] = deviations_by_size['15']
    output['strictly_decreasing_seeds'] = [s for s in valid if all(values_by_geometry[a][s] >
                                         values_by_geometry[b][s] for a, b in zip(sizes[:-1], sizes[1:]))]
    output['strictly_increasing_seeds'] = [s for s in valid if all(values_by_geometry[a][s] <
                                         values_by_geometry[b][s] for a, b in zip(sizes[:-1], sizes[1:]))]
    return output


def metric_value(row, scope, metric):
    block = row['metrics'][scope]
    return block[metric] if block is not None else None


def summarize_rows(rows, condition_seeds, geometries):
    index = {(r['source_condition'], r['seed'], r['patch_size'], r['dilation'], r['axis']): r for r in rows}
    if len(index) != len(rows):
        raise ValueError('Duplicate source/seed/probe entries.')
    expected = sum(len(seeds) for seeds in condition_seeds.values()) * len(geometries) * len(AXIS_NAMES)
    if len(index) != expected:
        raise ValueError(f'Incomplete sweep: expected {expected} rows, received {len(index)}.')
    means, trends, recovery = [], [], []
    sizes = [p for p, d in geometries if d == 1]
    support_comparisons = []
    for p, d in geometries:
        if d > 1:
            support_comparisons.extend([(f'dilation{d}_minus1_at{p}', (p, d), (p, 1)),
                                        (f'matched{p}d{d}_minus9d1', (p, d), (9, 1))])
    for condition, seeds in condition_seeds.items():
        for axis in AXIS_NAMES:
            for p, d in geometries:
                group = [index[condition, seed, p, d, axis] for seed in seeds]
                metrics = {scope: {metric: summarize([metric_value(r, scope, metric) for r in group])
                                   for metric in METRICS} for scope in SCOPES}
                means.append(dict(source_condition=condition, axis=axis, patch_size=p, dilation=d,
                                  planned_seeds=list(seeds), metrics=metrics))
            for scope in SCOPES:
                for metric in METRICS:
                    values = {str(p): {s: metric_value(index[condition, s, p, 1, axis], scope, metric)
                                      for s in seeds} for p in sizes}
                    trends.append(dict(source_condition=condition, axis=axis, scope=scope, metric=metric,
                                       **joint_valid_comparison(values, inference=(scope == 'local_target' and
                                                                                 metric == 'normalized_shift' and axis == 'BY'), seeds=seeds)))
                    for label, a, b in support_comparisons:
                        diffs, valid = [], []
                        for s in seeds:
                            av = metric_value(index[condition, s, *a, axis], scope, metric)
                            bv = metric_value(index[condition, s, *b, axis], scope, metric)
                            ok = finite(av) and finite(bv)
                            diffs.append(av - bv if ok else None)
                            if ok:
                                valid.append(s)
                        recovery.append(dict(source_condition=condition, axis=axis, scope=scope, metric=metric,
                                             comparison=label, planned_seeds=list(seeds), valid_seeds=valid, summary=summarize(diffs),
                                             per_seed=[dict(seed=s, difference=v) for s, v in zip(seeds, diffs)]))
    return means, trends, recovery


def summarize_training_curves(rows, condition_seeds, geometries, new_conditions):
    """Cross-training means and contrasts share the complete seed blocks at each probe."""
    if not all(condition in condition_seeds for condition in new_conditions.values()):
        return []
    fixed_conditions = {'9': 'p9_baseline', '27': 'p27_fixed', **new_conditions}
    ordered = dict(sorted(fixed_conditions.items(), key=lambda pair: int(pair[0])))
    shared_seeds = sorted(set.intersection(*(set(condition_seeds[c]) for c in ordered.values())))
    if not shared_seeds:
        raise ValueError('No paired seeds across training-size cohorts.')
    index = {(r['source_condition'], r['seed'], r['patch_size'], r['dilation'], r['axis']): r for r in rows}
    output = []
    for p, d in geometries:
        for axis in AXIS_NAMES:
            for scope in SCOPES:
                for metric in METRICS:
                    values = {size: {s: metric_value(index[condition, s, p, d, axis], scope, metric)
                                     for s in shared_seeds} for size, condition in ordered.items()}
                    inference = scope == 'local_target' and metric == 'normalized_shift' and axis == 'BY'
                    curve = joint_valid_comparison(values, inference=inference, seeds=shared_seeds)
                    curve['training_patch_sizes'] = curve.pop('probe_sizes')
                    if inference:
                        curve['inference_scope'] = (f'{len(ordered) - 1} adjacent training-size contrasts at this common probe; '
                                                    'exploratory Holm family, no across-probe correction.')
                    output.append(dict(probe_patch_size=p, probe_dilation=d, axis=axis, scope=scope, metric=metric,
                                       source_conditions=ordered, **curve))
    return output


def compare_reference(rows, reference_rows, atol=1e-6, rtol=1e-6):
    """Check shared geometries against all 90 published classifier diagnostics."""
    key = lambda r: (r['source_condition'], r['seed'], r['patch_size'], r['dilation'], r['axis'])
    reference = {key(r): r for r in reference_rows}
    checks, failures, compared, exact = [], [], 0, 0
    for row in rows:
        if row['source_condition'] not in SOURCES or (row['patch_size'], row['dilation']) not in ((9, 1), (27, 1), (27, 3)):
            continue
        old = reference[key(row)]
        compared += 1
        for scope in SCOPES:
            a, b = row['metrics'][scope], old['metrics'][scope]
            if a is None or b is None:
                if (a is None) != (b is None):
                    failures.append(dict(key=key(row), scope=scope, reason='scope definition mismatch'))
                continue
            for metric in (*METRICS, 'raw_delta', 'calibration_slope'):
                av, bv = a[metric], b[metric]
                if av is None or bv is None:
                    if (av is None) != (bv is None):
                        failures.append(dict(key=key(row), scope=scope, metric=metric, reason='undefined mismatch'))
                    continue
                aa, bb = np.asarray(av), np.asarray(bv)
                error = float(np.max(np.abs(aa - bb)))
                checks.append(error)
                exact += int(np.array_equal(aa, bb))
                if not np.allclose(aa, bb, atol=atol, rtol=rtol):
                    failures.append(dict(key=key(row), scope=scope, metric=metric, max_abs_error=error))
    if compared != 540:
        raise ValueError(f'Expected 540 shared rows from 90 classifiers; found {compared}.')
    return dict(passed=not failures, source_networks=90, shared_rows=compared, scalar_or_vector_checks=len(checks),
                bitwise_equal_checks=exact, max_abs_error=max(checks, default=None), atol=atol, rtol=rtol,
                failures=failures)


def main():
    global gray, make_model
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-run', 'runtime', 'data-dir', 'output', 'protocol'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--intermediate-run', type=Path)
    args = parser.parse_args()
    for key in ('source_run', 'runtime', 'data_dir', 'output', 'protocol', 'intermediate_run'):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
    started = datetime.now(timezone.utc)
    protocol = json.loads(args.protocol.read_text())
    design = validate_protocol(protocol, started)
    geometries = design['geometries']
    for relative, expected_hash in protocol.get('scientific_source_sha256', {}).items():
        if sha(args.runtime / relative) != expected_hash:
            raise ValueError(f'Scientific source differs from frozen protocol: {relative}')
    prepared_manifest = args.data_dir / 'prepared/manifest.json'
    if sha(prepared_manifest) != protocol['inputs']['prepared_manifest_sha256']:
        raise ValueError('Prepared-data manifest differs from frozen protocol.')
    for name in ('summary.json', 'frozen_sweep_per_seed.json', 'reference_compatibility.json'):
        if (args.output / name).exists():
            raise FileExistsError(f'Refusing to replace existing results: {args.output / name}')
    legacy = args.runtime / 'reproducibility/scale_diagnostics/run_scale_diagnostics.py'
    check_probe_parity(legacy)
    reference_dir = legacy.parent
    reference_summary = json.loads((reference_dir / 'summary.json').read_text())
    reference_rows = json.loads((reference_dir / 'frozen_sweep_per_seed.json').read_text())
    condition_seeds = {condition: SEEDS for condition in SOURCES}
    if args.intermediate_run:
        condition_seeds.update({condition: design['new_seeds'] for condition in design['new_conditions'].values()})
    conditions = list(condition_seeds)
    checkpoints, source_hashes = {}, {}
    for condition in conditions:
        run = args.source_run if condition in SOURCES else args.intermediate_run
        for seed in condition_seeds[condition]:
            jobid = f'E1_{condition}_s{seed:02d}'
            cp = run / 'jobs' / jobid / 'classify.pt'
            if not cp.is_file():
                raise FileNotFoundError(f'Every classifier in each planned cohort is required; missing {cp}')
            digest = sha(cp)
            if condition in SOURCES:
                matches = [v for k, v in reference_summary['source_hashes'].items()
                           if k.endswith('/jobs/' + jobid + '/classify.pt')]
                if matches != [digest]:
                    raise ValueError(f'Checkpoint does not match published source hash: {jobid}')
            checkpoints[condition, seed] = cp
            source_hashes[str(cp)] = digest
    sys.path.insert(0, str(args.runtime))
    from revision.models import make_model
    from revision.data import Bank
    from revision.illusions import AXES
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)
    bank = Bank(args.data_dir, synthetic=False)
    gray = bank.gray()
    if not np.array_equal(gray, np.asarray(reference_summary['gray'])):
        raise ValueError('Natural-data gray differs from the published probe gray.')
    import revision.spectral as spectral
    for path in (Path(__file__), args.protocol, legacy, reference_dir / 'summary.json',
                 reference_dir / 'frozen_sweep_per_seed.json', args.data_dir / 'prepared/manifest.json',
                 args.runtime / 'revision/models.py', args.runtime / 'revision/data.py',
                 args.runtime / 'revision/illusions.py', Path(spectral.__file__)):
        source_hashes[str(path)] = sha(path)
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    rows = []
    expected_config = {'p9_baseline': (9, 1), 'p27_fixed': (27, 1),
                       'p27_dilated': (27, 3),
                       **{condition: (int(size), 1) for size, condition in design['new_conditions'].items()}}
    for condition in conditions:
        for seed in condition_seeds[condition]:
            cp = checkpoints[condition, seed]
            checkpoint = torch.load(cp, map_location='cpu', weights_only=True)
            cfg = checkpoint['config']
            if (cfg['patch_size'], cfg.get('dilation', 1)) != expected_config[condition]:
                raise ValueError(f'Unexpected training geometry in {cp}')
            if cfg['seed'] != seed or cfg['condition'] != condition or cfg['stage'] != 'E1':
                raise ValueError(f'Checkpoint identity mismatch in {cp}')
            if cfg.get('readout', 'base') != 'base' or cfg.get('noise', 'iid') != 'iid':
                raise ValueError(f'Unexpected readout/noise in {cp}')
            net = make_model(cfg, seed)
            net.load_state_dict(checkpoint['state_dict'], strict=True)
            net.eval()
            if any(p.device.type != 'cpu' for p in net.parameters()):
                raise RuntimeError('Inference must remain on CPU.')
            for p, d in geometries:
                alt = altered(net, cfg, p, d)
                for axis in AXIS_NAMES:
                    rows.append(dict(source_condition=condition, seed=seed, source_checkpoint=str(cp),
                                     source_checkpoint_sha256=source_hashes[str(cp)], source_config=cfg,
                                     patch_size=p, target_size=p // 3, dilation=d, axis=axis,
                                     boundary_access_fraction=1 - max(p // 3 - 2*d, 0)**2 / (p // 3)**2,
                                     metrics=probe(alt, AXES[axis])))
            if (seed + 1) % 10 == 0:
                print(f'{condition}: {seed + 1}/{len(condition_seeds[condition])} classifiers evaluated', flush=True)
    compatibility = compare_reference(rows, reference_rows)
    save(args.output / 'frozen_sweep_per_seed.json', rows)
    save(args.output / 'reference_compatibility.json', compatibility)
    if not compatibility['passed']:
        raise RuntimeError('Published-probe compatibility failed; raw results retained, no trend summary produced.')
    means, trends, recovery = summarize_rows(rows, condition_seeds, geometries)
    training_curves = summarize_training_curves(rows, condition_seeds, geometries, design['new_conditions'])
    result = dict(schema_version=2, study=protocol['study'], started_utc=started.isoformat(),
                  finished_utc=datetime.now(timezone.utc).isoformat(),
                  elapsed_seconds=time.monotonic() - start, protocol_sha256=sha(args.protocol),
                  script_sha256=sha(__file__), training=False, cpu_threads=torch.get_num_threads(),
                  interop_threads=torch.get_num_interop_threads(), source_run=str(args.source_run),
                  python_version=sys.version, numpy_version=np.__version__, torch_version=torch.__version__,
                  intermediate_run=str(args.intermediate_run) if args.intermediate_run else None,
                  source_conditions=conditions, condition_planned_seeds=condition_seeds,
                  probe_geometries=geometries, n_source_networks=len(checkpoints), n_sweep_rows=len(rows),
                  gray=gray.tolist(), source_hashes=source_hashes, reference_compatibility=compatibility,
                  frozen_sweep=means, joint_valid_size_trends=trends, paired_recovery_contrasts=recovery,
                  joint_valid_training_size_trends=training_curves,
                  caveats=['Extension motivated by previously observed endpoint results; not the original primary endpoint.',
                           'Seed-bootstrap intervals; exact sign tests only for local BY adjacent contrasts, Holm-adjusted within each curve.',
                           'No correction across source-condition curves; no equivalence tests or unrestricted curve fitting.',
                           'Full original cohorts contain30seeds; new pilot cohorts contain10. Cross-training curves restrict every group to their shared planned seeds and common-valid subset.',
                           'All seeds share one fixed scene partition; they are not independent datasets.',
                           'Undefined calibrations remain undefined; adjacent contrasts use common valid seed blocks.',
                           'The boundary-access fraction counts spatial support, not a complete response law.',
                           'These calibrated model responses do not establish human appearance.'])
    save(args.output / 'summary.json', result)
    print(f'DONE: {len(checkpoints)} classifiers, {len(rows)} rows; published probe compatibility passed.', flush=True)


if __name__ == '__main__':
    main()
