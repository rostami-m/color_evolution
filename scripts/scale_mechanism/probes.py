"""Frozen-checkpoint spatial-support and functional chromatic diagnostics.

Every model is evaluated at its own gray for production parity, then at one
common reference gray. The diagnostic subset is declared before training.
These are model responses, not human appearance or neuronal cell identities.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '2'
os.environ.update(DEVICE='cpu', FORCE_CPU='1', REVISION_THREADS='2',
                  CUDA_VISIBLE_DEVICES='', PYTORCH_ENABLE_MPS_FALLBACK='0')

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

AMP = .15
AXES = {'BY': np.array([-.5, -.5, 1.]), 'RG': np.array([1., -1., 0.])}
CORE_GEOMETRIES = ((9, 1), (15, 1), (21, 1), (27, 1), (45, 1), (63, 1),
                   (81, 1), (27, 3), (45, 5), (63, 7), (81, 9))
TARGETS = (3, 5, 7, 9, 15, 21)
DIAGNOSTIC_DILATIONS = (1, 3, 5)
OUTER_EXTENTS = (27, 45, 81)
FUNCTIONAL_AXES = {'L': [1., 0., 0.], 'M': [0., 1., 0.], 'S': [0., 0., 1.],
                   'achromatic': [1., 1., 1.], 'RG': [1., -1., 0.], 'BY': [-.5, -.5, 1.]}
FUNCTIONAL_FREQUENCIES = (1, 2, 4, 8)
SCOPES = ('local_target', 'local_boundary', 'local_interior',
          'global_representation', 'output_logits')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        raise FloatingPointError('Non-finite diagnostic value; undefined calibration must be explicit None.')
    return value


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def validate_geometry(patch_size, target_size, dilation):
    from revision.models import Geometry
    geometry = Geometry(patch_size, target_size)
    if not isinstance(dilation, int) or dilation < 1:
        raise ValueError('Dilation must be a positive integer.')
    if (patch_size-target_size)//2 < dilation:
        raise ValueError('Target calibration must have enough surrounding pixels for the declared support.')
    return geometry


def altered(net, patch_size, target_size, dilation):
    """Change sampling geometry only; preserve all parameters including spatial readouts."""
    geometry = validate_geometry(patch_size, target_size, dilation)
    new = copy.deepcopy(net)
    new.geometry = geometry
    new.center = geometry.center
    new.dilation = int(dilation)
    new.conv1.dilation = (int(dilation), int(dilation))
    new.conv1.padding = (int(dilation), int(dilation))
    # Conv2d caches the F.pad argument used by nonzero padding modes.
    new.conv1._reversed_padding_repeated_twice = (int(dilation),)*4
    new.eval()
    return new


def probe_batch(patch_size, target_size, gray, axis, amplitude=AMP):
    """[neutral, target+, target-, uniform+, uniform-, surround+, surround-]."""
    from revision.models import Geometry
    geometry = Geometry(patch_size, target_size)
    gray, axis = np.asarray(gray, float), np.asarray(axis, float)
    if gray.shape != (3,) or axis.shape != (3,) or not np.isfinite(gray).all() or np.any(gray <= 0):
        raise ValueError('Probe requires finite, positive three-channel gray and three-channel axis.')
    if not np.isfinite(axis).all() or np.max(np.abs(amplitude*axis)) >= 1:
        raise ValueError('Probe contrasts must remain finite and positive in every cone channel.')
    x = np.broadcast_to(gray[None, :, None, None], (7, 3, patch_size, patch_size)).copy()
    c = geometry.center
    for sign, i in ((1, 1), (-1, 2)):
        x[i, :, c, c] = (gray*(1+sign*amplitude*axis))[:, None, None]
    for sign, i in ((1, 3), (-1, 4)):
        x[i] = (gray*(1+sign*amplitude*axis))[:, None, None]
    for sign, i in ((1, 5), (-1, 6)):
        x[i] = (gray*(1+sign*amplitude*axis))[:, None, None]
        x[i, :, c, c] = gray[:, None, None]
    return torch.tensor(x, dtype=torch.float32)


def projected(delta, slope):
    # The slope is computed in float32, preserving production calibration;
    # dot products use float64 exactly as the previous frozen diagnostic.
    delta, slope = np.asarray(delta, np.float64), np.asarray(slope, np.float64)
    if not np.isfinite(delta).all() or not np.isfinite(slope).all():
        raise FloatingPointError('Non-finite response or calibration.')
    denominator, numerator = float(slope@slope), float(delta@slope)
    return dict(raw_signed_projection=numerator,
                normalized_shift=numerator/denominator if denominator > 1e-14 else None,
                calibration_squared_norm=denominator,
                raw_delta=delta.tolist(), calibration_slope=slope.tolist(),
                raw_shift_l2=float(np.linalg.norm(delta)),
                undefined_reason=None if denominator > 1e-14 else 'calibration_squared_norm_not_above_1e-14')


def boundary_masks(geometry, dilation):
    p, c = geometry.patch_size, geometry.center
    target = np.zeros((p, p), bool); target[c, c] = True
    interior = np.zeros_like(target)
    if geometry.target_size > 2*dilation:
        interior[c.start+dilation:c.stop-dilation, c.start+dilation:c.stop-dilation] = True
    return target, target & ~interior, interior


@torch.no_grad()
def probe(net, gray, axis):
    """Published local/global formulas, plus explicit boundary decomposition."""
    p, t, c = net.geometry.patch_size, net.geometry.target_size, net.geometry.center
    x = probe_batch(p, t, gray, axis)
    f = net.features(x).numpy()
    h = net.representation(x).numpy()
    fslope = (f[3, :, p//2, p//2]-f[4, :, p//2, p//2])/(2*AMP)
    hslope = (h[1]-h[2])/(2*AMP)
    delta = (f[5]-f[6])/2
    target, boundary, interior = boundary_masks(net.geometry, net.dilation)
    # Keep the target reduction expression identical to production diagnostics.
    metrics = dict(local_target=projected(delta[:, c, c].mean((1, 2)), fslope),
                   local_boundary=projected(delta[:, boundary].mean(1), fslope),
                   local_interior=(projected(delta[:, c.start+net.dilation:c.stop-net.dilation,
                                                    c.start+net.dilation:c.stop-net.dilation].mean((1, 2)), fslope)
                                   if interior.any() else None),
                   global_representation=projected((h[5]-h[6])/2, hslope),
                   output_logits=None)
    if net.objective == 'classify':
        logits = net(x).numpy()
        metrics['output_logits'] = projected((logits[5]-logits[6])/2, (logits[1]-logits[2])/(2*AMP))
    return metrics


def diagnostic_selected(descriptor):
    return (descriptor['condition_family'] == 'core'
            and descriptor['partition'] in ('S0', 'S2')
            and descriptor['training_patch_size'] in (9, 27, 45)
            and descriptor['training_dilation'] == 1
            and descriptor['seed'] in range(60, 70)
            and descriptor['mode'] in ('classify', 'untrained'))


def induction_geometries(descriptor):
    p, d = descriptor['training_patch_size'], descriptor['training_dilation']
    geometries = CORE_GEOMETRIES if descriptor['condition_family'] in ('core', 'support') else tuple(dict.fromkeys(((9, 1), (p, d))))
    result = [('cross_geometry', size, size//3, dil) for size, dil in geometries]
    if diagnostic_selected(descriptor):
        result += [('fixed_canvas', 81, t, dil) for t in TARGETS for dil in DIAGNOSTIC_DILATIONS]
        # 81/target9 is already present in the fixed-canvas block. Cross-family
        # duplicates with the conventional one-third-target sweep are retained:
        # they are distinct protocol families, with identical expected values.
        result += [('outer_extent', size, 9, dil) for size in OUTER_EXTENTS if size != 81
                   for dil in DIAGNOSTIC_DILATIONS]
    return result


def functional_patterns(side=81):
    """Spatial RMS=1 patterns; opposite phases are supplied by +/- stimulation."""
    coordinates = np.arange(side)-(side-1)/2
    yield dict(pattern='uniform', orientation_degrees=None, cycles_per_canvas=0, phase_degrees=None), np.ones((side, side))
    for orientation in (0, 90):
        ramp = np.broadcast_to(coordinates[None, :], (side, side))
        if orientation == 90:
            ramp = ramp.T
        edge = np.sign(ramp)
        edge /= np.sqrt(np.mean(edge**2))
        yield dict(pattern='edge', orientation_degrees=orientation, cycles_per_canvas=None, phase_degrees=None), edge
        for cycles in FUNCTIONAL_FREQUENCIES:
            for phase in (0, 90):
                pattern = np.sin(2*np.pi*cycles*ramp/side + np.deg2rad(phase))
                pattern /= np.sqrt(np.mean(pattern**2))
                yield dict(pattern='grating', orientation_degrees=orientation,
                           cycles_per_canvas=cycles, phase_degrees=phase), pattern


def functional_stimuli(gray, axis, pattern, amplitude=AMP):
    gray, axis = np.asarray(gray, float), np.asarray(axis, float)
    axis = axis/np.sqrt(np.mean(axis**2))
    modulation = amplitude*axis[:, None, None]*pattern[None]
    if np.max(np.abs(modulation)) >= 1:
        raise ValueError('Functional probe creates a nonpositive cone excitation.')
    base = np.broadcast_to(gray[:, None, None], modulation.shape)
    return torch.tensor(np.stack((base, base*(1+modulation), base*(1-modulation))), dtype=torch.float32), axis


def layer_metrics(values, side=81):
    """Keep signed unit responses, avoiding any weight-threshold classification."""
    delta = (values[1]-values[2])/2
    baseline = values[0]
    roi = slice(9, side-9)
    center = side//2
    return dict(center_baseline=baseline[:, center, center].tolist(),
                center_plus=(values[1, :, center, center]-baseline[:, center, center]).tolist(),
                center_minus=(values[2, :, center, center]-baseline[:, center, center]).tolist(),
                center_odd_half_difference=delta[:, center, center].tolist(),
                roi_odd_mean=delta[:, roi, roi].mean((1, 2), dtype=np.float64).tolist(),
                roi_odd_rms=np.sqrt(np.mean(delta[:, roi, roi].astype(np.float64)**2, axis=(1, 2))).tolist(),
                roi=[roi.start, roi.stop])


@torch.no_grad()
def functional_probe(net, gray):
    """114 declared rows per selected net; all at the same 81/27/d1 geometry."""
    net = altered(net, 81, 27, 1)
    for name, axis in FUNCTIONAL_AXES.items():
        for pattern_meta, pattern in functional_patterns():
            x, normalized_axis = functional_stimuli(gray, axis, pattern)
            pre = net.conv1(x)
            post = net.act(pre)
            features = net.act(net.bottleneck(post))
            h = net.representation(x).numpy()
            yield dict(axis=name, axis_rms_normalized=normalized_axis.tolist(),
                       **pattern_meta, patch_size=81, target_size=27, dilation=1,
                       spatial_rms=float(np.sqrt(np.mean(pattern**2))),
                       rms_cone_contrast=AMP,
                       spatial_frequency_cycles_per_pixel=(pattern_meta['cycles_per_canvas']/81
                           if pattern_meta['cycles_per_canvas'] is not None else None),
                       metrics=dict(conv1_pre_relu=layer_metrics(pre.numpy()),
                                    conv1_post_relu=layer_metrics(post.numpy()),
                                    bottleneck=layer_metrics(features.numpy()),
                                    global_representation=dict(baseline=h[0].tolist(),
                                        plus=(h[1]-h[0]).tolist(), minus=(h[2]-h[0]).tolist(),
                                        odd_half_difference=((h[1]-h[2])/2).tolist())))


def parity_check(metrics, record, axis, identity, atol=1e-6, rtol=1e-5):
    source = record['illusions']['axes'][axis]
    pair = {r['surround_contrast']: r for r in source['simultaneous']}
    failures, errors, nulls = [], [], 0
    pairs = []
    for scope, field in (('local_target', 'local_target_shift'),
                          ('global_representation', 'readout_shift'),
                          ('local_interior', 'local_interior_shift')):
        a, b = pair[-AMP][field], pair[AMP][field]
        expected = (b-a)/2 if a is not None and b is not None else None
        actual = metrics[scope]['normalized_shift'] if metrics[scope] is not None else None
        pairs.append((scope, expected, actual))
    for scope, field in (('local_target', 'calibration_local_norm'),
                          ('global_representation', 'calibration_readout_norm')):
        pairs.append((field, source[field]**2, metrics[scope]['calibration_squared_norm']))
    for field, expected, actual in pairs:
        if actual is None or expected is None:
            nulls += 1
            if (actual is None) != (expected is None):
                failures.append(dict(identity=identity, field=field, reason='undefined mismatch'))
        else:
            errors.append(abs(actual-expected))
            if not np.isclose(actual, expected, atol=atol, rtol=rtol):
                failures.append(dict(identity=identity, field=field, expected=expected, actual=actual))
    return dict(checks=len(pairs), undefined_checks=nulls, max_abs_error=max(errors, default=0.), failures=failures)


def manifest_models(run, protocol):
    run = Path(run)
    conditions = {row['condition']: row for row in protocol['conditions']}
    if len(conditions) != len(protocol['conditions']):
        raise ValueError('Duplicate protocol condition.')
    jobs = json.loads((run/'manifest.json').read_text())
    planned_jobs = {f"E1_{condition['condition']}_s{seed:02d}"
                    for condition in conditions.values() for seed in condition['seeds']}
    seen, descriptors = set(), []
    for job in jobs:
        command = job['command']
        if command.count('--config') != 1:
            raise ValueError('Each job must declare exactly one config.')
        path = Path(command[command.index('--config')+1])
        config = json.loads(path.read_text())
        condition = conditions[config['condition']]
        if job['id'] != config['id'] or job['id'] in seen:
            raise ValueError('Manifest/config identity is duplicate or inconsistent.')
        if config['seed'] not in condition['seeds'] or config['models'] != condition['models']:
            raise ValueError('Manifest seed or model modes differ from the protocol.')
        for key, default in (('patch_size', None), ('dilation', 1), ('padding_mode', 'zeros'),
                             ('noise', 'iid'), ('readout', 'base'), ('surround_mode', 'standard'), ('epochs', 80)):
            if config.get(key, default) != condition[key]:
                raise ValueError(f'Config/condition mismatch: {key}')
        seen.add(job['id'])
        for mode in config['models']:
            descriptors.append(dict(source_job_id=job['id'], source_condition=config['condition'],
                condition_family=condition['family'], partition=condition['partition'], seed=config['seed'], mode=mode,
                training_patch_size=config['patch_size'], training_dilation=config.get('dilation', 1),
                training_padding_mode=config.get('padding_mode', 'zeros'), readout=config.get('readout', 'base'),
                source_config=config, source_config_path=str(path)))
    if seen != planned_jobs or len(jobs) != len(planned_jobs):
        raise ValueError('Manifest does not contain the complete prospective job matrix.')
    return descriptors


def verify_completion(run, protocol_path, descriptors):
    path = Path(run)/'completion_audit.json'
    audit = json.loads(path.read_text())
    if audit.get('status') != 'passed' or audit.get('protocol_sha256') != sha(protocol_path):
        raise ValueError('A passing, protocol-matched completion audit is required.')
    if (audit.get('model_json_records') != len(descriptors)
            or audit.get('model_checkpoints') != len(descriptors)
            or audit.get('completed_jobs') != len({d['source_job_id'] for d in descriptors})):
        raise ValueError('Independent completion audit has incorrect complete-cohort counts.')
    expected = {str(Path(run)/'jobs'/d['source_job_id']/f"{d['mode']}{suffix}")
                for d in descriptors for suffix in ('.pt', '.json')}
    hashes = audit.get('source_files_sha256', {})
    if not expected.issubset(hashes):
        raise ValueError('Completion audit omits planned checkpoints or native records.')
    for name, value in hashes.items():
        if not Path(name).is_file() or sha(name) != value:
            raise ValueError(f'Artifact changed since independent completion audit: {name}')
    return dict(status='passed', path=str(path), sha256=sha(path), verified_model_artifacts=len(expected))


def validate_probe_plan(protocol, descriptors):
    plan = protocol['probes']
    expected = dict(amplitude=AMP, axes=list(AXES), core_geometries=[list(g) for g in CORE_GEOMETRIES],
                    core_families=['core', 'support'],
                    fixed_canvas=dict(patch_size=81, target_sizes=list(TARGETS), dilations=list(DIAGNOSTIC_DILATIONS)),
                    outer_extent=dict(patch_sizes=list(OUTER_EXTENTS), target_size=9, dilations=list(DIAGNOSTIC_DILATIONS)),
                    mechanism_selection=dict(families=['core'], partitions=['S0','S2'], patch_sizes=[9,27,45],
                        dilations=[1], seeds=list(range(60,70)), models=['classify','untrained'], expected_models=120))
    for key, value in expected.items():
        if plan.get(key) != value:
            raise ValueError(f'Frozen probe plan mismatch: {key}')
    functional = dict(patch_size=81, target_size=27, dilation=1, axes=list(FUNCTIONAL_AXES),
                      rms_cone_contrast=AMP, patterns=['uniform','horizontal_edge','vertical_edge','grating'],
                      grating_cycles_per_canvas=list(FUNCTIONAL_FREQUENCIES),
                      grating_orientations_degrees=[0,90], grating_phases_degrees=[0,90],
                      polarity_pair=True, rows_per_model=114, total_rows=13680,
                      axis_normalization='unit RMS across the three cone-contrast components',
                      spatial_normalization='unit RMS over the entire physical pattern')
    for key, value in functional.items():
        if plan['functional'].get(key) != value:
            raise ValueError(f'Frozen functional probe plan mismatch: {key}')
    gray = np.asarray(plan['reference_gray_lms'], float)
    if gray.shape != (3,) or not np.isfinite(gray).all() or np.any(gray <= 0):
        raise ValueError('Invalid common reference gray.')
    selected = [d for d in descriptors if diagnostic_selected(d)]
    if len(selected) != 120:
        raise ValueError('Functional/independent-geometry subset must contain exactly 120 models.')
    return dict(n_models=len(descriptors), n_native_rows=2*len(descriptors),
                n_induction_rows=sum(2*len(induction_geometries(d)) for d in descriptors),
                n_diagnostic_models=len(selected), n_functional_rows=114*len(selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--runtime', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--protocol', type=Path)
    args = parser.parse_args()
    run, output, runtime = args.run.resolve(), args.output.resolve(), args.runtime.resolve()
    protocol_path = args.protocol.resolve() if args.protocol else run/'protocol.json'
    sys.path.insert(0, str(runtime)); sys.path.insert(0, str(Path(__file__).parent))
    from revision.models import make_model
    from revision.data import Bank
    from queue_runner import verify_freeze
    started = datetime.now(timezone.utc)
    protocol = json.loads(protocol_path.read_text())
    frozen_time = datetime.fromisoformat(protocol['frozen_at_utc'].replace('Z', '+00:00'))
    if frozen_time.tzinfo is None or frozen_time >= started:
        raise ValueError('Protocol must be frozen before probing.')
    frozen = verify_freeze(run, runtime)
    if Path(frozen['protocol']).resolve() != protocol_path:
        raise ValueError('Protocol differs from queue freeze.')
    descriptors = manifest_models(run, protocol)
    expected = validate_probe_plan(protocol, descriptors)
    completion = verify_completion(run, protocol_path, descriptors)
    gray = np.asarray(protocol['probes']['reference_gray_lms'], float)
    if not np.array_equal(gray, Bank(Path(protocol['inputs']['data_dir']), synthetic=False).gray()):
        raise ValueError('Reference gray differs from the original training data.')
    native_grays = {partition: Bank(Path(assignment['data_dir']), synthetic=False).gray()
                   for partition, assignment in protocol['partitions'].items()}
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True); torch.set_grad_enabled(False)
    output.mkdir(parents=True, exist_ok=True)
    filenames = ('induction.jsonl', 'native_gray.jsonl', 'functional.jsonl')
    for name in (*filenames, 'summary.json', 'native_compatibility.json'):
        if (output/name).exists() or (output/(name+'.tmp')).exists():
            raise FileExistsError(f'Refusing to replace prior diagnostic output: {output/name}')
    handles = {name: (output/(name+'.tmp')).open('w') for name in filenames}
    counts = {name: 0 for name in filenames}
    def emit(name, row):
        handles[name].write(json.dumps(clean(row), separators=(',', ':'), allow_nan=False)+'\n')
        counts[name] += 1
    parity = dict(checks=0, undefined_checks=0, max_abs_error=0., failures=[], atol=1e-6, rtol=1e-5)
    source_hashes = {str(p): sha(p) for p in (Path(__file__), protocol_path, run/'manifest.json', run/'freeze.json')}
    start = time.monotonic()
    try:
        for index, desc in enumerate(descriptors):
            cp = run/'jobs'/desc['source_job_id']/f"{desc['mode']}.pt"
            rp = cp.with_suffix('.json')
            checkpoint = torch.load(cp, map_location='cpu', weights_only=True)
            record = json.loads(rp.read_text())
            config = desc['source_config']
            if checkpoint['config'] != config or record['config'] != config or checkpoint['mode'] != desc['mode']:
                raise ValueError(f'Checkpoint or native identity mismatch: {cp}')
            objective = 'regress' if desc['mode'] == 'regress' else 'classify'
            net = make_model(config, config['seed'], objective=objective)
            net.load_state_dict(checkpoint['state_dict'], strict=True); net.eval()
            if net.conv1.padding_mode != desc['training_padding_mode']:
                raise ValueError('Runtime did not preserve checkpoint padding mode.')
            source_hashes[str(cp)], source_hashes[str(rp)] = sha(cp), sha(rp)
            source_hashes[desc['source_config_path']] = sha(desc['source_config_path'])
            metadata = {k: v for k, v in desc.items() if k not in ('source_config', 'source_config_path')}
            metadata.update(source_checkpoint=str(cp), source_checkpoint_sha256=source_hashes[str(cp)],
                            native_gray_lms=record['cardinal_axes_reference_lms'],
                            learned_or_fixed_b=float(net.b.detach()) if hasattr(net, 'b') else None)
            native_gray = np.asarray(record['cardinal_axes_reference_lms'], float)
            if not np.array_equal(native_gray, native_grays[desc['partition']]):
                raise ValueError('Saved native gray differs from that partition training data.')
            for axis_name, axis in AXES.items():
                metrics = probe(net, native_gray, axis)
                emit('native_gray.jsonl', dict(**metadata, family='native_parity',
                    patch_size=net.geometry.patch_size, target_size=net.geometry.target_size, dilation=net.dilation,
                    padding_mode=net.conv1.padding_mode, axis=axis_name, probe_gray_kind='native_training_gray',
                    probe_gray_lms=native_gray.tolist(), metrics=metrics))
                check = parity_check(metrics, record, axis_name, [desc['source_job_id'], desc['mode'], axis_name])
                parity['checks'] += check['checks']; parity['undefined_checks'] += check['undefined_checks']
                parity['max_abs_error'] = max(parity['max_abs_error'], check['max_abs_error'])
                parity['failures'].extend(check['failures'])
            for family, p, t, d in induction_geometries(desc):
                altered_net = altered(net, p, t, d)
                target, boundary, interior = boundary_masks(altered_net.geometry, d)
                for axis_name, axis in AXES.items():
                    emit('induction.jsonl', dict(**metadata, family=family, patch_size=p, target_size=t,
                        dilation=d, padding_mode=altered_net.conv1.padding_mode, axis=axis_name,
                        probe_gray_kind='common_original_training_gray', probe_gray_lms=gray.tolist(),
                        boundary_access_fraction=float(boundary.sum()/target.sum()),
                        target_pixels=int(target.sum()), boundary_pixels=int(boundary.sum()),
                        interior_pixels=int(interior.sum()), metrics=probe(altered_net, gray, axis)))
            if diagnostic_selected(desc):
                for row in functional_probe(net, gray):
                    emit('functional.jsonl', dict(**metadata, family='functional',
                        probe_gray_kind='common_original_training_gray', probe_gray_lms=gray.tolist(),
                        padding_mode=net.conv1.padding_mode, **row))
            if (index+1) % 40 == 0:
                for handle in handles.values():
                    handle.flush()
                print(f'Probed {index+1}/{len(descriptors)} models; {counts}', flush=True)
    finally:
        for handle in handles.values():
            handle.close()
    actual = dict(n_models=len(descriptors), n_native_rows=counts['native_gray.jsonl'],
                  n_induction_rows=counts['induction.jsonl'], n_diagnostic_models=sum(diagnostic_selected(d) for d in descriptors),
                  n_functional_rows=counts['functional.jsonl'])
    if actual != expected:
        raise AssertionError(f'Incomplete diagnostic output: {actual} versus {expected}')
    verify_freeze(run, runtime); verify_completion(run, protocol_path, descriptors)
    parity.update(passed=not parity['failures'], n_native_rows=counts['native_gray.jsonl'])
    save(output/'native_compatibility.json', parity)
    if not parity['passed']:
        raise RuntimeError('Native parity failed; temporary raw rows retained for diagnosis.')
    for name in filenames:
        (output/(name+'.tmp')).replace(output/name)
    summary = dict(schema_version=1, status='complete', started_utc=started.isoformat(),
        finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-start,
        protocol_sha256=sha(protocol_path), script_sha256=sha(__file__), source_run=str(run),
        expected_counts=expected, actual_counts=actual, native_compatibility=parity,
        completion_audit=completion, reference_gray_lms=gray.tolist(), training=False,
        cpu_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        outputs={name: dict(path=str(output/name), sha256=sha(output/name), rows=counts[name]) for name in filenames},
        source_hashes=source_hashes,
        interpretation=['Model response diagnostics; no human appearance or neuronal-cell identification.',
            'Local calibration uses uniform fields; global calibration uses target-only modulation.',
            'Native parity uses each training partition gray; all scientific comparisons share one reference gray.',
            'Common probes preserve weights/readout/padding and explicitly alter only geometry and dilation.',
            'Empty interiors and zero calibrations remain null, never zero-filled.',
            'Functional axes and spatial patterns each have unit RMS; cone-contrast RMS is 0.15.',
            'Functional diagnostics and independent geometry use a prospective 120-model subset.'])
    save(output/'summary.json', summary)
    print(f'DONE: {actual}', flush=True)


if __name__ == '__main__':
    main()
