#!/usr/bin/env python3
"""Rebuild focused evidence from completed jobs, saved weights, and prepared spectra.

No exported outcome table supplies model responses or weight measurements.
Native training performance and decoder results are read from that run's own
experiment JSON; weight, common/native-gray spatial probes, and uniform-cone
responses are recomputed from its saved parameters. Output must be new.
"""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '2'
os.environ.update(DEVICE='cpu', FORCE_CPU='1', CUDA_VISIBLE_DEVICES='',
                  PYTHONDONTWRITEBYTECODE='1', PYTORCH_ENABLE_MPS_FALLBACK='0')
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
import geometry_probes as gp
from revision.analysis import network_summary
from revision.data import Bank
from revision.experiments import null_calibration
from revision.amplitude_metrics import filter_scores
from revision.models import make_model

MAIN = {'S0_p9_d1', 'S0_p15_d1', 'S0_p27_d1', 'S0_p27_d3'}
SCOPES = [('local_target', 'local'), ('global_representation', 'global'),
          ('local_boundary', 'boundary'), ('local_interior', 'interior'), ('output_logits', 'output')]
FIELDS = ('normalized_shift', 'raw_signed_projection', 'calibration_squared_norm', 'raw_shift_l2')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def finite(v):
    return v is not None and math.isfinite(float(v))


def family(config):
    if config.get('padding_mode', 'zeros') != 'zeros' or config.get('noise', 'iid') != 'iid':
        return 'factorial'
    return 'support' if config.get('dilation', 1) != 1 else 'core'


def native_odd(record, axis, field):
    pair = {r['surround_contrast']: r for r in record['illusions']['axes'][axis]['simultaneous']}
    a, b = pair[gp.AMP][field], pair[-gp.AMP][field]
    return (float(a)-float(b))/2 if finite(a) and finite(b) else None


def numeric_record(net, record, config, gray, null):
    weights = net.conv1.weight.detach().numpy()
    normalized = network_summary(weights, null['threshold'])
    amplitude, score = filter_scores(net.conv1.weight)
    metrics = dict(chromatic_amplitude=float(amplitude.mean()),
        normalized_chromatic_energy=normalized['normalized_chromatic_power'],
        normalized_threshold_fraction=normalized['double_opponent_fraction'],
        continuous_D=normalized['double_opponency_score'],
        amplitude_opponent_count=float((score > null['legacy_threshold']).sum()),
        accuracy=record['performance']['test'].get('accuracy'), r2=record['performance']['test'].get('r2'))
    for axis in gp.AXES:
        for name, field in [('local', 'local_target_shift'), ('global', 'readout_shift')]:
            metrics[f'production_native_gray_{name}_{axis}'] = native_odd(record, axis, field)
    for prefix, p, d in [('common9', 9, 1), ('reference_gray_native', config['patch_size'], config.get('dilation', 1))]:
        model = gp.altered(net, p, p//3, d)
        for axis, direction in gp.AXES.items():
            response = gp.probe(model, gray, direction)
            for scope, short in SCOPES:
                block = response[scope]
                metrics[f'{prefix}_{short}_{axis}'] = None if block is None else block['normalized_shift']
                for field in FIELDS[1:]:
                    metrics[f'{prefix}_{short}_{axis}_{field}'] = None if block is None else block[field]
    metrics['learned_b'] = record.get('learned_or_fixed_b')
    for part in ('train', 'validation', 'test', 'illuminant_extrapolation'):
        for field in ('r2', 'rmse_kelvin', 'accuracy'):
            metrics[f'performance_{part}_{field}'] = record['performance'].get(part, {}).get(field)
    for point in record.get('decodability', {}).get('rows', []):
        for field in ('test_classification_accuracy', 'test_illuminant_r2', 'test_illuminant_rmse',
                      'constant_train_mean_test_rmse', 'majority_train_class_test_accuracy'):
            metrics[f"decoder_noise{point['sensor_noise']}_{field}"] = point.get(field)
    curve = record.get('learning_curve', [])
    metrics['training_final_loss'] = curve[-1]['loss'] if curve else None
    metrics['training_last20_mean_loss'] = float(np.mean([x['loss'] for x in curve[-20:]])) if curve else None
    return metrics


def fixed_weight_rows(net, gray, seed):
    rows = []
    for p, d in ((9, 1), (15, 1), (27, 1), (27, 3)):
        for axis, direction in gp.AXES.items():
            response = gp.probe(gp.altered(net, p, p//3, d), gray, direction)
            for scope, _ in SCOPES:
                for field in FIELDS:
                    block = response[scope]
                    rows.append(dict(condition='S0_p9_d1', partition='S0', mode='classify', family='cross_geometry',
                        patch_size=p, target_size=p//3, dilation=d, padding_mode=net.conv1.padding_mode,
                        axis=axis, scope=scope, metric=field, seed=seed, value=None if block is None else block[field]))
    return rows


def uniform_cone_rows(net, gray, config, mode):
    """Original uniform stimulus: RMS-normalized cone axis, ±0.15, float32.

    The reported response is pre-ReLU conv1 at pixel(40,40) on81/27/d1,
    with strict sign opposition and no threshold or appearance calibration.
    """
    net = gp.altered(net, 81, 27, 1)
    axes = {}
    for name, axis in zip(('L', 'M', 'S'), np.eye(3)):
        axis = axis/np.sqrt(np.mean(axis**2))
        modulation = gp.AMP*axis[:, None, None]*np.ones((1, 81, 81))
        base = np.broadcast_to(gray[:, None, None], modulation.shape)
        x = torch.tensor(np.stack((base, base*(1+modulation), base*(1-modulation))), dtype=torch.float32)
        pre = net.conv1(x).numpy()
        axes[name] = ((pre[1]-pre[2])/2)[:, 40, 40].astype(float)
    ident = dict(condition=config['condition'], mode=mode, seed=config['seed'])
    rows = [dict(**ident, unit=i, **{a: float(v[i]) for a, v in axes.items()}) for i in range(len(axes['L']))]
    l, m, s = axes['L'], axes['M'], axes['S']
    lm, by = l*m < 0, s*(l+m) < 0
    counts = dict(**ident, partition=config['condition'].split('_')[0], layer='conv1_pre_relu', units=len(l),
        LM_sign_opponent_units=int(lm.sum()), S_vs_LM_sign_opponent_units=int(by.sum()),
        either_sign_opponent_units=int((lm|by).sum()), nonzero_cone_response_units=int(((l!=0)|(m!=0)|(s!=0)).sum()))
    return rows, counts


def grouped_rows(networks):
    groups = defaultdict(list)
    for row in networks:
        groups[(row['condition'], row['mode'])].append(row)
    meta = {'condition', 'partition', 'family', 'seed', 'mode', 'patch_size', 'dilation'}
    result = []
    for (condition, mode), rows in sorted(groups.items()):
        for metric in sorted(set().union(*(set(r)-meta for r in rows))):
            vals = np.asarray([r[metric] for r in rows if finite(r.get(metric))], dtype=float)
            result.append(dict(condition=condition, partition=rows[0]['partition'], mode=mode,
                patch_size=rows[0]['patch_size'], dilation=rows[0]['dilation'], metric=metric,
                mean=float(vals.mean()) if len(vals) else None, median=float(np.median(vals)) if len(vals) else None,
                n=len(vals), n_total=len(rows), undefined_seeds=';'.join(str(r['seed']) for r in sorted(rows, key=lambda r:r['seed']) if not finite(r.get(metric)))))
    return result


def summarize(values, seeds, draws, bootstrap_seed):
    valid = [s for s in seeds if finite(values[s])]
    v = np.asarray([values[s] for s in valid], float)
    out = dict(mean=float(v.mean()) if len(v) else None, ci95=None, n=len(v), n_total=len(seeds),
        valid_seeds=valid, undefined_seeds=[s for s in seeds if s not in valid],
        values_by_seed={str(s): values[s] for s in seeds}, median=float(np.median(v)) if len(v) else None,
        median_ci95=None, minimum=float(v.min()) if len(v) else None, maximum=float(v.max()) if len(v) else None,
        negative_count=int((v<0).sum()))
    if len(v) > 1:
        samples = v[np.random.default_rng(bootstrap_seed).integers(len(v), size=(draws, len(v)))]
        out['ci95'] = np.quantile(samples.mean(axis=1), [.025, .975]).tolist()
        out['median_ci95'] = np.quantile(np.median(samples, axis=1), [.025, .975]).tolist()
    return out


def contrast_families(networks, plan):
    lookup = {(r['condition'], r['mode'], r['seed']): r for r in networks}
    results, incomplete = {}, {}
    for key, family_plan in plan['families'].items():
        assert family_plan['family_size'] == len(family_plan['contrasts']), f'Invalid multiplicity family: {key}'
        missing = set()
        for c in family_plan['contrasts']:
            for term in c['terms']:
                for seed in c['seeds']:
                    if (term['condition'], term['mode'], seed) not in lookup:
                        missing.add((term['condition'], term['mode'], seed))
        if missing:
            incomplete[key] = dict(missing_model_records=len(missing), missing=sorted(missing))
            continue  # Never shrink a frozen family to available conditions.
        contrasts = []
        for c in family_plan['contrasts']:
            values = {}
            for seed in c['seeds']:
                operands = [lookup[(t['condition'], t['mode'], seed)].get(t['metric']) for t in c['terms']]
                values[seed] = sum(t['coefficient']*float(v) for t, v in zip(c['terms'], operands)) if all(finite(v) for v in operands) else None
            v = [x for x in values.values() if finite(x)]
            positive, negative = sum(x>0 for x in v), sum(x<0 for x in v)
            n = positive+negative
            p = min(1., 2*sum(math.comb(n, i) for i in range(min(positive, negative)+1))/2**n) if n else 1.
            row = {k: c[k] for k in ('id', 'label', 'expected_direction', 'partition', 'terms')}
            row.update(summary=summarize(values, c['seeds'], plan['bootstrap_draws'], plan['bootstrap_seed']),
                sign_test=dict(two_sided_p=p if v else None, n_nonzero=n, n_positive=positive,
                               n_negative=negative, n_ties=len(v)-n, holm_family_size=family_plan['family_size']))
            contrasts.append(row)
        order = sorted(range(len(contrasts)), key=lambda i: contrasts[i]['sign_test']['two_sided_p'] if contrasts[i]['sign_test']['two_sided_p'] is not None else 1.)
        previous = 0.
        for rank, i in enumerate(order):
            p = contrasts[i]['sign_test']['two_sided_p']
            previous = max(previous, min(1., (len(order)-rank)*(p if p is not None else 1.)))
            contrasts[i]['sign_test']['holm_p'] = previous if p is not None else None
        results[key] = dict(purpose=family_plan['purpose'], family_size=family_plan['family_size'], contrasts=contrasts)
    return results, incomplete


def compare_csv(actual, reference, keys, string_fields=()):
    ref = {tuple(r[k] for k in keys): r for r in csv.DictReader(Path(reference).open())}
    failures, checked, missing, subset_groups = [], 0, 0, 0
    for row in csv.DictReader(Path(actual).open()):
        key = tuple(row[k] for k in keys)
        if key not in ref:
            missing += 1
            continue
        if Path(actual).name == 'group_summary.csv' and row['n_total'] != ref[key]['n_total']:
            subset_groups += 1
            continue  # Individual-model rows still checked; a different seed cohort has different means.
        for field, value in row.items():
            if field not in ref[key]:
                continue
            expected = ref[key][field]
            if field in keys or field in string_fields:
                same = value == expected
            elif value == '' or expected == '':
                same = value == expected
            else:
                same = math.isclose(float(value), float(expected), abs_tol=1e-10, rel_tol=1e-8)
            checked += 1
            if not same:
                failures.append(dict(key=key, field=field, actual=value, expected=expected))
    status = 'failed' if failures else 'not_compared' if not checked else 'partially_compared' if missing or subset_groups else 'passed'
    return dict(checked_values=checked, rows_absent_from_reference=missing, different_seed_count_groups_skipped=subset_groups, failures=failures,
                atol=1e-10, rtol=1e-8, status=status)


def compare_families(actual, reference):
    failures, checked = [], 0
    for name, family in actual.items():
        old = {c['id']:c for c in reference[name]['contrasts']}
        assert family['family_size'] == reference[name]['family_size']
        for c in family['contrasts']:
            for section in ('summary', 'sign_test'):
                for key, value in c[section].items():
                    expected = old[c['id']][section][key]
                    if isinstance(value, dict):
                        pairs = [(value[k], expected[k]) for k in value]
                    elif isinstance(value, list):
                        assert len(value) == len(expected)
                        pairs = list(zip(value, expected))
                    else:
                        pairs = [(value, expected)]
                    for v, e in pairs:
                        checked += 1
                        same = (v is None and e is None) if v is None or e is None else math.isclose(v, e, abs_tol=1e-10, rel_tol=1e-8)
                        if not same: failures.append(dict(contrast=c['id'], section=section, field=key, actual=v, expected=e))
    return dict(checked_values=checked, complete_families=len(actual), failures=failures,
                status='failed' if failures else 'passed' if checked else 'not_compared')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', nargs='+', required=True, type=Path, help='One or more completed job trees, each containing jobs/.')
    p.add_argument('--data-dir', required=True, type=Path, help='S0 data directory defining the common reference gray.')
    p.add_argument('--output', required=True, type=Path, help='New analysis directory; existing directory is never overwritten.')
    p.add_argument('--scope', choices=['main', 'sensitivity', 'controls', 'all', 'everything'], default='main')
    p.add_argument('--models', nargs='+', choices=['untrained', 'classify', 'regress', 'shuffled'])
    p.add_argument('--compare-to', type=Path, help='Optional independent check against retained source_data; never supplies computed values.')
    p.add_argument('--require-complete-contrasts', action='store_true')
    a = p.parse_args()
    if a.output.exists():
        p.error('Output already exists; choose a new directory.')
    out = a.output.resolve(); out.mkdir(parents=True)
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True); torch.set_grad_enabled(False)
    gray = Bank(a.data_dir.resolve()).gray()
    kinds = ['main', 'sensitivity', 'controls'] if a.scope == 'everything' else ['main', 'sensitivity'] if a.scope == 'all' else [a.scope]
    declared = {f.stem: json.loads(f.read_text()) for kind in kinds for f in (ROOT/'configs'/kind).glob('*.json')}
    allowed = set(declared)
    jobs = {}
    for run in a.run:
        for folder in sorted((run/'jobs').iterdir()):
            if folder.is_dir() and folder.name in allowed:
                if folder.name in jobs:
                    p.error(f'Duplicate job supplied: {folder.name}')
                jobs[folder.name] = folder
    if not jobs:
        p.error('No completed jobs match the declared configuration scope.')
    networks, fixed, cone_rows, cone_counts, input_hashes, identities = [], [], [], [], {}, []
    for ident, folder in sorted(jobs.items()):
        config = json.loads((folder/'config.json').read_text())
        # A backend sensitivity may change device, but may not silently reuse
        # a published condition name for a different scientific configuration.
        scientific = lambda c: {k:v for k,v in c.items() if k != 'training_device'}
        if scientific(config) != scientific(declared[ident]):
            raise ValueError(f'Scientific configuration differs from the retained design: {ident}')
        input_hashes[str((folder/'config.json').resolve())] = sha(folder/'config.json')
        modes = a.models or config.get('models', ['untrained', 'classify', 'regress', 'shuffled'])
        null = null_calibration(config, out)
        for mode in modes:
            cp, rp = folder/f'{mode}.pt', folder/f'{mode}.json'
            if not cp.is_file() or not rp.is_file():
                raise FileNotFoundError(f'Incomplete requested model: {ident}/{mode}')
            ck, record = torch.load(cp, map_location='cpu', weights_only=True), json.loads(rp.read_text())
            if ck['config'] != config or record['config'] != config or ck['mode'] != mode or record['mode'] != mode:
                raise ValueError(f'Checkpoint/config/record identity mismatch: {ident}/{mode}')
            for path in (cp, rp): input_hashes[str(path.resolve())] = sha(path)
            net = make_model(config, config['seed'], objective='regress' if mode == 'regress' else 'classify')
            net.load_state_dict(ck['state_dict'], strict=True); net.eval()
            numeric = numeric_record(net, record, config, gray, null)
            row = dict(condition=config['condition'], partition=config['condition'].split('_')[0],
                family=family(config), seed=config['seed'], mode=mode, patch_size=config['patch_size'],
                dilation=config.get('dilation', 1), **numeric)
            networks.append(row); identities.append((config['condition'], mode, config['seed']))
            if config['condition'] == 'S0_p9_d1' and mode == 'classify':
                fixed.extend(fixed_weight_rows(net, gray, config['seed']))
            if (config['condition'] in {'S0_p9_d1', 'S0_p27_d1', 'S2_p9_d1', 'S2_p27_d1'}
                    and config['seed'] in range(60, 70) and mode in ('untrained', 'classify')):
                raw, count = uniform_cone_rows(net, gray, config, mode)
                cone_rows.extend(raw); cone_counts.append(count)
    groups = grouped_rows(networks)
    source = out/'source_data'; source.mkdir()
    for filename, rows in [('network_measurements.csv', networks), ('group_summary.csv', groups),
            ('fixed_weights_probe_measurements.csv', fixed), ('uniform_cone_responses.csv', cone_rows),
            ('uniform_cone_sign_counts.csv', cone_counts)]:
        write_csv(source/filename, rows)
    factorial = []
    for row in networks:
        if (row['partition'] in ('S0','S2') and row['patch_size'] in (27,45)
                and row['seed'] in range(60,70) and row['mode']=='classify'):
            config = json.loads((jobs[f"E1_{row['condition']}_s{row['seed']:02d}"]/'config.json').read_text())
            factorial.append({k:row[k] for k in ('condition','partition','patch_size','dilation','seed','mode','common9_local_BY','amplitude_opponent_count')}
                | dict(padding_mode=config.get('padding_mode','zeros'), noise=config.get('noise','iid')))
    write_csv(source/'factorial_control_measurements.csv', factorial)
    plan = json.loads((ROOT/'protocol/focused_contrasts.json').read_text())
    families, incomplete = contrast_families(networks, plan)
    save(source/'retained_contrast_families.json', families)
    save(source/'incomplete_contrast_families.json', incomplete)
    contrasts = []
    for key, f in families.items():
        for c in f['contrasts']:
            s, test = c['summary'], c['sign_test']; ci = s['ci95'] or [None, None]
            contrasts.append(dict(family=key, id=c['id'], partition=c['partition'], mean=s['mean'],
                ci_low=ci[0], ci_high=ci[1], median=s['median'], n=s['n'], n_total=s['n_total'],
                n_positive=test['n_positive'], n_negative=test['n_negative'], n_ties=test['n_ties'],
                two_sided_p=test['two_sided_p'], holm_p=test['holm_p'], family_size=f['family_size']))
    for name, members in [('support27', ['support27']), ('normalized', ['normalized']),
                          ('factorial_control', ['factorial_two_way', 'factorial_three_way'])]:
        write_csv(source/f'{name}_contrasts.csv', [c for c in contrasts if c['family'] in members])
    manifest = dict(schema_version=2, source='Completed jobs and saved model parameters', reference_gray_lms=gray.tolist(),
        main_conditions=sorted(MAIN), main_seeds=sorted({r['seed'] for r in networks if r['condition'] in MAIN}),
        jobs=len(jobs), model_records=len(networks), source_files_sha256=input_hashes,
        data_manifest_sha256=sha(a.data_dir/'prepared/manifest.json'),
        prepared_bank_sha256={s:sha(a.data_dir/'prepared'/f'{s}_bank.npy') for s in ('train','validation','test')},
        supplied_scope=a.scope, regenerated_from_weights=['weight metrics','common/native reference-gray spatial probes','fixed-weight probes','uniform-cone responses'],
        read_from_this_runs_native_results=['held-out task performance','decoder results','training losses','production native-gray summaries'],
        complete_contrast_families=list(families), incomplete_contrast_families={k:v['missing_model_records'] for k,v in incomplete.items()},
        script_sha256=sha(__file__), scientific_sources_sha256={str(f.relative_to(ROOT/'code')):sha(f) for f in (ROOT/'code').rglob('*.py')})
    save(source/'manifest.json', manifest)
    checks = {}
    if a.compare_to:
        for name, keys, strings in [
            ('network_measurements.csv', ['condition','mode','seed'], ['partition','family']),
            ('group_summary.csv', ['condition','mode','metric'], ['partition','undefined_seeds']),
            ('fixed_weights_probe_measurements.csv', ['condition','mode','seed','patch_size','dilation','axis','scope','metric'], ['partition','family','padding_mode']),
            ('uniform_cone_responses.csv', ['condition','mode','seed','unit'], []),
            ('uniform_cone_sign_counts.csv', ['condition','mode','seed'], ['partition','layer'])]:
            if (source/name).exists(): checks[name] = compare_csv(source/name, a.compare_to/name, keys, strings)
        checks['retained_contrast_families.json'] = compare_families(families, json.loads((a.compare_to/'retained_contrast_families.json').read_text()))
        save(out/'comparison.json', checks)
    report = dict(status='passed' if not any(c['failures'] for c in checks.values()) else 'failed',
        jobs=len(jobs), model_records=len(networks), group_summaries=len(groups),
        fixed_probe_records=len(fixed), functional_models=len(cone_counts),
        complete_contrast_families=list(families), incomplete_contrast_families=list(incomplete),
        comparison_failures=sum(len(c['failures']) for c in checks.values()),
        comparison_status='not_requested' if not checks else 'failed' if any(c['failures'] for c in checks.values()) else
            'partially_compared' if any(c['status'] != 'passed' for c in checks.values()) else 'passed')
    save(out/'analysis_report.json', report); print(json.dumps(report, indent=2))
    if report['status'] != 'passed' or (a.require_complete_contrasts and incomplete):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
