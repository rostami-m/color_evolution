"""Evaluate all split/relative-support expansion arms using an identical probe gray.

Numerical feature and representation probes preserve the published diagnostics.
Regressors retain their one-output heads; head projections are deliberately not
called logits or compared to classifier logits. All calibration vectors, nulls,
and planned seed denominators are retained. This script performs no training.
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
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

TRAINING_SIZES = (9, 15, 45)
SPLITS = ('S0', 'S1', 'S2', 'S3')
SEEDS = tuple(range(50, 60))
CONDITIONS = tuple((split, size, 1) for split in SPLITS for size in TRAINING_SIZES) + (('S0', 27, 1), ('S0', 27, 3), ('S0', 45, 5))
MODES = ('untrained', 'classify', 'regress', 'shuffled')
GEOMETRIES = ((9, 1), (15, 1), (21, 1), (27, 1), (45, 1), (63, 1), (81, 1),
              (27, 3), (45, 5), (63, 7), (81, 9))
AXIS_NAMES = ('BY', 'RG')
SCOPES = ('local_target', 'global_representation', 'output_logits', 'local_interior')
METRICS = ('raw_signed_projection', 'normalized_shift', 'calibration_squared_norm')
amp = .15
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 20261204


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


def condition_name(split, patch_size, dilation):
    return f'{split}_p{patch_size}_d{dilation}'


def expected_conditions():
    return {condition_name(split, size, d): dict(split=split, patch_size=size, dilation=d)
            for split, size, d in CONDITIONS}


def validate_protocol(protocol, now):
    """Resolve the final frozen schema before evaluating any expansion artifact."""
    frozen = datetime.fromisoformat(protocol['frozen_at_utc'].replace('Z', '+00:00'))
    if frozen.tzinfo is None or frozen >= now:
        raise ValueError('Protocol must have a timezone-aware freeze time before execution.')
    if protocol.get('study') != 'scale_scene_support_expansion':
        raise ValueError('Only the frozen scene/support expansion protocol is accepted.')
    if protocol['training']['seeds'] != list(SEEDS) or protocol['training']['models'] != list(MODES):
        raise ValueError('Expansion requires exactly fresh seeds50–59 and all four model modes.')
    if protocol['training'].get('noise') != 'iid':
        raise ValueError('Expansion noise must remain iid.')
    sweep = protocol['frozen_sweep']
    expected = dict(probe_geometries=[list(g) for g in GEOMETRIES], axes=list(AXIS_NAMES),
                    contrast_amplitude=.15, models=list(MODES), seeds=list(SEEDS), new_seeds=list(SEEDS),
                    bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED)
    for key, value in expected.items():
        if sweep.get(key) != value:
            raise ValueError(f'Frozen probe mismatch for {key}: expected {value!r}')
    if protocol['analysis']['bootstrap_draws'] != BOOTSTRAP_DRAWS or protocol['analysis']['bootstrap_seed'] != BOOTSTRAP_SEED:
        raise ValueError('Unexpected expansion bootstrap specification.')
    declared = {}
    for condition in protocol['conditions']:
        name = condition['condition']
        if name in declared:
            raise ValueError('Duplicate expansion condition declaration.')
        declared[name] = dict(split=condition['partition'], patch_size=condition['patch_size'], dilation=condition['dilation'])
    if declared != expected_conditions():
        raise ValueError('Protocol must specify exactly the 12 scene-sweep and three additional support conditions.')
    if set(protocol['partitions']) != set(SPLITS):
        raise ValueError('Expected the four frozen scene partitions S0–S3.')
    for partition in protocol['partitions'].values():
        train, validation, test = (partition[k] for k in ('train', 'validation', 'test'))
        if len(train) != 4 or len(validation) != 2 or len(test) != 2 or sorted(train+validation+test) != list(range(1,9)):
            raise ValueError('Each partition must allocate all eight scenes once, 4/2/2.')
    reference = np.asarray(sweep['reference_gray_lms'], dtype=float)
    if reference.shape != (3,) or not np.isfinite(reference).all() or np.any(reference <= 0):
        raise ValueError('Reference gray must be one finite positive three-channel vector.')
    if Path(sweep['reference_gray_data_dir']).resolve() != Path(protocol['inputs']['data_dir']).resolve():
        raise ValueError('Common-gray source must be the original prepared data.')
    return declared


def check_probe_parity(legacy_path):
    """Stimulus construction and projection calculations are verbatim published code."""
    def functions(path):
        return {n.name: ast.dump(n, include_attributes=False)
                for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)}
    legacy, current = functions(legacy_path), functions(Path(__file__))
    for name in ('probe_batch', 'projected'):
        if legacy[name] != current[name]:
            raise RuntimeError(f'Numerical function {name} differs from published diagnostics.')


def altered(net, config, p, d, padding='zeros'):
    cfg = dict(config, patch_size=p, dilation=d)
    # The default constructor is a classifier, so passing objective is essential
    # for loading a regressor's one-output head without changing its parameters.
    new = make_model(cfg, cfg['seed'], objective=net.objective)
    new.load_state_dict(net.state_dict(), strict=True)
    new.conv1.padding_mode = padding
    return new.eval()


# BEGIN_VERBATIM_LEGACY_PROBES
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
# END_VERBATIM_LEGACY_PROBES


@torch.no_grad()
def probe(net, axis):
    """Same feature/readout formulas as published, for either training objective."""
    p = net.geometry.patch_size
    c = net.geometry.center
    x = probe_batch(p, axis)
    f = net.features(x).numpy()
    h = net.representation(x).numpy()
    fslope = (f[3, :, p//2, p//2] - f[4, :, p//2, p//2]) / (2*amp)
    hslope = (h[1] - h[2]) / (2*amp)
    delta = (f[5] - f[6]) / 2
    local = projected(delta[:, c, c].mean((1, 2)), fslope)
    global_ = projected((h[5] - h[6])/2, hslope)
    logits = None
    if net.objective == 'classify':
        logit = net(x).numpy()
        lslope = (logit[1] - logit[2]) / (2*amp)
        logits = projected((logit[5] - logit[6])/2, lslope)
    radius = net.dilation
    interior = slice(c.start + radius, c.stop - radius)
    inner = projected(delta[:, interior, interior].mean((1, 2)), fslope) if interior.stop > interior.start else None
    return dict(local_target=local, global_representation=global_, output_logits=logits, local_interior=inner)


def finite(value):
    return value is not None and np.isfinite(value)


@lru_cache(maxsize=32)
def bootstrap_indices(n):
    return np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, (BOOTSTRAP_DRAWS, n))


def summarize(values, bootstrap=True):
    valid = np.asarray([float(v) for v in values if finite(v)])
    n = len(valid)
    result = dict(n_planned=len(values), n_valid=n, n_undefined=len(values)-n)
    if n:
        result.update(mean=float(valid.mean()), median=float(np.median(valid)),
                      min=float(valid.min()), max=float(valid.max()),
                      positive=int((valid > 0).sum()), negative=int((valid < 0).sum()),
                      zero=int((valid == 0).sum()))
        if bootstrap:
            result['ci95'] = np.percentile(valid[bootstrap_indices(n)].mean(1), [2.5, 97.5]).tolist()
    return result


def metric_value(row, scope, metric='normalized_shift'):
    block = row['metrics'][scope]
    return block[metric] if block is not None else None


def joint_valid_curve(values_by_size, seeds=SEEDS):
    """Use the same complete seed blocks at every size; never replace nulls by zero."""
    if any(set(values) != set(seeds) for values in values_by_size.values()):
        raise ValueError('Every size must retain every planned seed, including null values.')
    sizes = sorted(values_by_size, key=int)
    valid = [s for s in seeds if all(finite(v[s]) for v in values_by_size.values())]
    return dict(training_patch_sizes=list(map(int, sizes)), planned_seeds=list(seeds),
                n_planned=len(seeds), n_joint_valid=len(valid), valid_seeds=valid,
                undefined_seeds=[s for s in seeds if s not in valid],
                means={str(size): summarize([values_by_size[size][s] if s in valid else None for s in seeds])
                       for size in sizes},
                per_seed={str(size): [dict(seed=s, value=values_by_size[size][s]) for s in seeds] for size in sizes})


def index_rows(rows):
    key = lambda r: (r['source_condition'], r['seed'], r['mode'], r['patch_size'], r['dilation'], r['axis'])
    index = {key(r): r for r in rows}
    expected = {(c, s, m, p, d, a) for c in expected_conditions() for s in SEEDS for m in MODES
                for p, d in GEOMETRIES for a in AXIS_NAMES}
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError('Expansion probes require exactly all 13200 planned unique rows.')
    reference_gray = np.asarray(rows[0]['probe_gray_lms'], dtype=float)
    if reference_gray.shape != (3,) or not np.isfinite(reference_gray).all():
        raise ValueError('Common probe gray must be one finite three-channel vector.')
    for row in rows:
        if not np.array_equal(row['probe_gray_lms'], reference_gray):
            raise ValueError('Cross-probe matrix mixes reference gray values.')
        descriptor = expected_conditions()[row['source_condition']]
        if (row['split'], row['training_patch_size'], row['training_dilation']) != (
                descriptor['split'], descriptor['patch_size'], descriptor['dilation']):
            raise ValueError('Row condition and training geometry disagree.')
        if row['probe_gray_kind'] != 'common_original_training_gray':
            raise ValueError('Scientific cross-probe rows must all use the same reference gray.')
    return index


def summarize_rows(rows):
    index = index_rows(rows)
    means, curves, recovery = [], [], []
    for condition, descriptor in expected_conditions().items():
        for mode in MODES:
            for p, d in GEOMETRIES:
                for axis in AXIS_NAMES:
                    group = [index[condition, s, mode, p, d, axis] for s in SEEDS]
                    metrics = {scope: {metric: summarize([metric_value(r, scope, metric) for r in group],
                                                         bootstrap=(metric == 'normalized_shift'))
                                       for metric in METRICS} for scope in SCOPES}
                    means.append(dict(source_condition=condition, split=descriptor['split'],
                                      training_patch_size=descriptor['patch_size'], training_dilation=descriptor['dilation'],
                                      mode=mode, patch_size=p, dilation=d, axis=axis,
                                      planned_seeds=list(SEEDS), metrics=metrics))
            for p, d in GEOMETRIES:
                if d == 1:
                    continue
                for axis in AXIS_NAMES:
                    for scope in ('local_target', 'global_representation'):
                        for label, b in ((f'matched{p}d{d}_minus9d1', (9, 1)),
                                         (f'dilation{d}_minus1_at{p}', (p, 1))):
                            values, valid = [], []
                            for seed in SEEDS:
                                av = metric_value(index[condition, seed, mode, p, d, axis], scope)
                                bv = metric_value(index[condition, seed, mode, *b, axis], scope)
                                ok = finite(av) and finite(bv)
                                values.append(av-bv if ok else None)
                                if ok:
                                    valid.append(seed)
                            recovery.append(dict(source_condition=condition, split=descriptor['split'],
                                                 training_patch_size=descriptor['patch_size'], training_dilation=descriptor['dilation'],
                                                 mode=mode, axis=axis, scope=scope, comparison=label,
                                                 planned_seeds=list(SEEDS), valid_seeds=valid, summary=summarize(values),
                                                 per_seed=[dict(seed=s, difference=v) for s, v in zip(SEEDS, values)]))
    for split in SPLITS:
        for mode in MODES:
            for p, d in (*GEOMETRIES, ('native_geometry_common_gray', 1)):
                for axis in AXIS_NAMES:
                    for scope in ('local_target', 'global_representation'):
                        values = {str(t): {s: metric_value(index[condition_name(split, t, 1), s, mode,
                                                                t if isinstance(p, str) else p, d, axis], scope)
                                          for s in SEEDS} for t in TRAINING_SIZES}
                        curves.append(dict(split=split, mode=mode, probe_patch_size=p, probe_dilation=d,
                                           axis=axis, scope=scope, metric='normalized_shift',
                                           probe_gray_kind='common_original_training_gray',
                                           **joint_valid_curve(values)))
    return means, curves, recovery


def compare_native(rows, native_records, atol=1e-6, rtol=1e-5):
    """Compare EACH net at its own training gray with its production probes.

    This audit deliberately never compares production native-gray responses with
    the scientific common-reference-gray sweep, even at the same geometry.
    """
    failures, errors, checks, nulls = [], [], 0, 0
    seen = set()
    expected = {(condition, seed, mode, axis) for condition in expected_conditions()
                for seed in SEEDS for mode in MODES for axis in AXIS_NAMES}
    scope_fields = dict(local_target='local_target_shift', global_representation='readout_shift',
                        local_interior='local_interior_shift')
    for row in rows:
        identity = (row['source_condition'], row['seed'], row['mode'], row['axis'])
        if identity in seen or identity not in expected:
            raise ValueError('Duplicate or unexpected native-gray parity identity.')
        seen.add(identity)
        descriptor = expected_conditions()[row['source_condition']]
        if row['probe_gray_kind'] != 'native_training_gray' or (row['patch_size'], row['dilation']) != (
                descriptor['patch_size'], descriptor['dilation']):
            raise ValueError('Native parity must use each training geometry and its own training gray.')
        source_record = native_records[identity[:3]]
        if not np.array_equal(row['probe_gray_lms'], source_record['cardinal_axes_reference_lms']):
            raise ValueError('Native probe was evaluated at a different gray from its saved production result.')
        source = source_record['illusions']['axes'][row['axis']]
        pair = {r['surround_contrast']: r for r in source['simultaneous']}
        for scope, field in scope_fields.items():
            lower, upper = pair[-amp][field], pair[amp][field]
            expected_value = (upper-lower)/2 if finite(upper) and finite(lower) else None
            actual = metric_value(row, scope)
            checks += 1
            if actual is None or expected_value is None:
                nulls += 1
                if (actual is None) != (expected_value is None):
                    failures.append(dict(identity=identity, field=scope, reason='undefined mismatch'))
            else:
                error = abs(actual-expected_value)
                errors.append(error)
                if not np.isclose(actual, expected_value, atol=atol, rtol=rtol):
                    failures.append(dict(identity=identity, field=scope, expected=expected_value, actual=actual, error=error))
        for scope, field in (('local_target', 'calibration_local_norm'),
                             ('global_representation', 'calibration_readout_norm')):
            expected_value = source[field]**2
            actual = metric_value(row, scope, 'calibration_squared_norm')
            checks += 1
            errors.append(abs(actual-expected_value))
            if not np.isclose(actual, expected_value, atol=atol, rtol=rtol):
                failures.append(dict(identity=identity, field=field, expected=expected_value, actual=actual))
    if seen != expected:
        raise ValueError('Native parity audit requires all 1200 native-gray axis records.')
    return dict(passed=not failures, native_axis_rows=len(seen), checks=checks,
                undefined_checks=nulls, max_abs_error=max(errors, default=0.),
                atol=atol, rtol=rtol, failures=failures,
                gray_policy="Each native parity probe uses that split's own training gray; scientific sweep uses one common reference gray.")


def verify_completion_audit(run, protocol):
    path = Path(run)/'completion_audit.json'
    completion = json.loads(path.read_text())
    if completion.get('status') != 'passed':
        raise ValueError('A passing independent complete-cohort audit is required.')
    counts = dict(completed_jobs=150, model_json_records=600, model_checkpoints=600)
    if any(completion.get(k) != v for k, v in counts.items()):
        raise ValueError('Completion audit must cover all 150 jobs and 600 model records/checkpoints.')
    if completion.get('protocol_sha256') != sha(protocol):
        raise ValueError('Completion audit describes a different protocol.')
    checksums = completion.get('source_files_sha256', {})
    checkpoints = {str(Path(run)/'jobs'/f'E1_{c}_s{s:02d}'/f'{m}.pt')
                   for c in expected_conditions() for s in SEEDS for m in MODES}
    records = {str(Path(p).with_suffix('.json')) for p in checkpoints}
    if not (checkpoints | records).issubset(checksums):
        raise ValueError('Completion audit does not cover all 600 checkpoints and records.')
    changed = [name for name, checksum in checksums.items()
               if not Path(name).is_file() or sha(name) != checksum]
    if changed:
        raise ValueError(f'Artifacts changed since completion audit: {changed}')
    return dict(status='passed', audit_path=str(path), audit_sha256=sha(path),
                protocol_sha256=sha(protocol), source_artifacts_verified=len(checksums),
                checkpoints_verified=len(checkpoints), native_records_verified=len(records))


def partition_data_from_manifest(run):
    """Resolve data roots from the independently audited per-job commands."""
    manifest = json.loads((Path(run)/'manifest.json').read_text())
    planned = {f'E1_{c}_s{s:02d}': c for c in expected_conditions() for s in SEEDS}
    if len(manifest) != len(planned) or {j['id'] for j in manifest} != set(planned):
        raise ValueError('Manifest does not contain exactly the 150 planned expansion jobs.')
    data_dirs = {}
    for job in manifest:
        condition = planned[job['id']]
        split = expected_conditions()[condition]['split']
        command = job['command']
        if command.count('--data-dir') != 1:
            raise ValueError('Each job must declare exactly one prepared-data directory.')
        path = Path(command[command.index('--data-dir')+1]).resolve()
        if split in data_dirs and data_dirs[split] != path:
            raise ValueError('A scene split cannot silently use different data roots.')
        data_dirs[split] = path
    return data_dirs


def main():
    global gray, make_model
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'runtime', 'data-dir', 'protocol', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    for key, value in vars(args).items():
        setattr(args, key, value.resolve())
    started = datetime.now(timezone.utc)
    protocol = json.loads(args.protocol.read_text())
    conditions = validate_protocol(protocol, started)
    for name in ('summary.json', 'frozen_sweep_per_seed.json', 'native_gray_probe_per_seed.json', 'native_compatibility.json'):
        if (args.output/name).exists():
            raise FileExistsError(f'Refusing to replace existing results: {args.output/name}')
    sys.path.insert(0, str(args.runtime)); sys.path.insert(0, str(Path(__file__).parent))
    from queue_runner import verify_freeze
    frozen = verify_freeze(args.run, args.runtime)
    if Path(frozen['protocol']).resolve() != args.protocol:
        raise ValueError('Supplied protocol is not the one frozen for this run.')
    completion = verify_completion_audit(args.run, args.protocol)
    from revision.models import make_model
    from revision.data import Bank
    from revision.illusions import AXES
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True); torch.set_grad_enabled(False)
    original_gray = Bank(args.data_dir, synthetic=False).gray()
    reference_gray = np.asarray(protocol['frozen_sweep']['reference_gray_lms'], dtype=float)
    if not np.array_equal(original_gray, reference_gray):
        raise ValueError('Frozen common gray does not match the original training data.')
    data_dirs = partition_data_from_manifest(args.run)
    if data_dirs != {split: Path(partition['data_dir']).resolve() for split, partition in protocol['partitions'].items()}:
        raise ValueError('Audited job data paths disagree with the protocol scene partitions.')
    native_grays = {split: Bank(path, synthetic=False).gray() for split, path in data_dirs.items()}
    legacy = args.runtime/'reproducibility/scale_diagnostics/run_scale_diagnostics.py'
    check_probe_parity(legacy)
    if sha(args.data_dir/'prepared/manifest.json') != protocol['inputs']['prepared_manifest_sha256']:
        raise ValueError('Original reference-gray prepared data differs from frozen protocol.')
    if Path(protocol['inputs']['data_dir']).resolve() != args.data_dir:
        raise ValueError('Reference data directory differs from frozen inputs.')
    source_hashes = {str(p): sha(p) for p in (Path(__file__), args.protocol, legacy, args.run/'freeze.json', args.run/'manifest.json')}
    for path in {args.data_dir/'prepared/manifest.json', *(p/'prepared/manifest.json' for p in data_dirs.values())}:
        source_hashes[str(path)] = sha(path)
    native_records, native_rows, rows = {}, [], []
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for condition, descriptor in conditions.items():
        split, t, training_d = descriptor['split'], descriptor['patch_size'], descriptor['dilation']
        for seed in SEEDS:
            jobdir = args.run/'jobs'/f'E1_{condition}_s{seed:02d}'
            for mode in MODES:
                cp, rp = jobdir/f'{mode}.pt', jobdir/f'{mode}.json'
                checkpoint = torch.load(cp, map_location='cpu', weights_only=True)
                cfg = checkpoint['config']; result = json.loads(rp.read_text())
                if checkpoint.get('mode') != mode or result['config'] != cfg:
                    raise ValueError(f'Checkpoint/result identity mismatch: {cp}')
                if (cfg['patch_size'], cfg['seed'], cfg['condition'], cfg['dilation']) != (t, seed, condition, training_d):
                    raise ValueError(f'Checkpoint geometry/identity mismatch: {cp}')
                if not np.array_equal(np.asarray(result['cardinal_axes_reference_lms']), native_grays[split]):
                    raise ValueError(f"Native gray does not match that split's prepared training data: {rp}")
                objective = 'regress' if mode == 'regress' else 'classify'
                net = make_model(cfg, seed, objective=objective)
                net.load_state_dict(checkpoint['state_dict'], strict=True); net.eval()
                if any(p.device.type != 'cpu' for p in net.parameters()):
                    raise RuntimeError('Probe inference must remain on CPU.')
                native_records[condition, seed, mode] = result
                source_hashes[str(cp)] = sha(cp); source_hashes[str(rp)] = sha(rp)
                common_metadata = dict(source_condition=condition, split=split, training_patch_size=t,
                                       training_dilation=training_d, seed=seed, mode=mode,
                                       source_checkpoint=str(cp), source_checkpoint_sha256=source_hashes[str(cp)],
                                       source_config=cfg, native_gray_lms=native_grays[split].tolist())
                gray = native_grays[split]
                for axis in AXIS_NAMES:
                    native_rows.append(dict(**common_metadata, patch_size=t, target_size=t//3,
                                            dilation=training_d, axis=axis, probe_gray_kind='native_training_gray',
                                            probe_gray_lms=gray.tolist(), metrics=probe(net, AXES[axis])))
                gray = reference_gray
                for p, d in GEOMETRIES:
                    alt = altered(net, cfg, p, d)
                    for axis in AXIS_NAMES:
                        rows.append(dict(**common_metadata, patch_size=p, target_size=p//3, dilation=d, axis=axis,
                                         probe_gray_kind='common_original_training_gray', probe_gray_lms=gray.tolist(),
                                         boundary_access_fraction=1-max(p//3-2*d, 0)**2/(p//3)**2,
                                         metrics=probe(alt, AXES[axis])))
            if (seed-SEEDS[0]+1) % 5 == 0:
                print(f'{condition}: {seed-SEEDS[0]+1}/{len(SEEDS)} seeds, all four modes evaluated at native and reference grays', flush=True)
    verify_freeze(args.run, args.runtime); verify_completion_audit(args.run, args.protocol)
    compatibility = compare_native(native_rows, native_records)
    save(args.output/'frozen_sweep_per_seed.json', rows)
    save(args.output/'native_gray_probe_per_seed.json', native_rows)
    save(args.output/'native_compatibility.json', compatibility)
    if not compatibility['passed']:
        raise RuntimeError('Native-gray compatibility failed; raw outputs retained but no complete summary produced.')
    means, curves, recovery = summarize_rows(rows)
    result = dict(schema_version=4, status='complete', study=protocol['study'], started_utc=started.isoformat(),
                  finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-start,
                  protocol_sha256=sha(args.protocol), script_sha256=sha(__file__), training=False,
                  frozen_sweep_rows_sha256=sha(args.output/'frozen_sweep_per_seed.json'),
                  native_gray_probe_rows_sha256=sha(args.output/'native_gray_probe_per_seed.json'),
                  cpu_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                  python_version=sys.version, numpy_version=np.__version__, torch_version=torch.__version__,
                  source_run=str(args.run), conditions=conditions, modes=MODES, seeds=SEEDS,
                  probe_geometries=GEOMETRIES, n_source_networks=len(native_records), n_sweep_rows=len(rows),
                  n_native_gray_rows=len(native_rows), reference_gray_lms=reference_gray.tolist(),
                  native_gray_by_split={s:g.tolist() for s,g in native_grays.items()},
                  split_data_dirs={s:str(p) for s,p in data_dirs.items()},
                  source_hashes=source_hashes, completion_audit=completion, native_compatibility=compatibility,
                  frozen_sweep=means, joint_valid_training_size_trends=curves, paired_recovery_contrasts=recovery,
                  inference='Descriptive intervals only; planned split/relative-support contrasts belong to analyze.py.',
                  caveats=['Fresh seeds50–59; no pooling with historical or fresh-confirmation seeds.',
                           'Scene partitions overlap; these are related sensitivity analyses, not independent datasets.',
                           'Scientific cross-probe responses all use one original-data reference gray. Native-gray records only audit production probe parity.',
                           'Native training-gray and common-reference-gray measurements must not be equated merely because their geometry matches.',
                           'Missing or zero calibrations remain null; curves use common-valid seed blocks.',
                           'Regressor output_logits is intentionally undefined; feature and representation probes are unchanged.',
                           'These model responses do not establish human appearance or biological mechanisms.'])
    save(args.output/'summary.json', result)
    print(f'DONE: {len(native_records)} networks, {len(rows)} reference-gray rows, {len(native_rows)} native-gray parity rows.', flush=True)


if __name__ == '__main__':
    main()
