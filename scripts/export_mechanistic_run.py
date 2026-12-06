#!/usr/bin/env python3
"""Export freshly generated mechanistic measurements for the paper renderers.

Requires a completed, unmodified 30-seed build_queue run, raw-cone decoding
from that run, and its freshly computed checkpoint diagnostics. No packaged
outcome table is read. Statistical formulas live in revision.aggregate and
reanalyze_mechanistic.py; this script checks provenance and transports inputs.
"""
import argparse
from collections import Counter
import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'vision-research-mpl'))
CODE = Path(__file__).resolve().parents[1]/'code'
sys.path.insert(0, str(CODE))
from revision.build_queue import build
from revision.common import digest


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def compact(record, config, source):
    """Keep per-network statistical inputs; do not calculate or alter metrics."""
    keep = ('seed', 'mode', 'metrics', 'performance', 'validation_gate',
            'learned_or_fixed_b', 'cardinal_axes_log_lms_degrees',
            'cardinal_axes_reference_lms', 'sensitivity', 'weighting',
            'context_cross_evaluation')
    out = {key: record[key] for key in keep if key in record}
    out.update(config=config, source=source)
    if 'illusions' in record:
        axes = {}
        for axis, values in record['illusions']['axes'].items():
            axes[axis] = {key: values[key] for key in
                          ('calibration_local_norm', 'calibration_readout_norm', 'simultaneous', 'checkerboard')}
            for kind, fields in (
                    ('cornsweet', ('polarity', 'near_signed_difference', 'distant_signed_difference')),
                    ('mach', ('control', 'low_join_signed_residual', 'high_join_signed_residual'))):
                axes[axis][kind] = [{key: point[key] for key in fields} for point in values[kind]]
            axes[axis]['watercolor'] = {control: {key: point[key] for key in
                                        ('near_contour_shift', 'far_interior_shift')}
                                        for control, point in values['watercolor'].items()}
        out['illusions'] = {'axes': axes}
    curve = record.get('learning_curve')
    if isinstance(curve, dict):
        out['optimization'] = {key: value for key, value in curve.items() if key != 'curve'}
        out['optimization']['generations'] = len(curve['curve'])
    return out


def complete_configs(run):
    """Require exactly the specified scientific design; CPU/MPS may differ."""
    with tempfile.TemporaryDirectory(prefix='vr-design-') as tmp:
        with contextlib.redirect_stdout(io.StringIO()):
            build(CODE, tmp, seeds=30, include81=False, smoke=False)
        expected = {p.stem: read(p) for p in (Path(tmp)/'configs').glob('*.json')}
    paths = {p.stem: p for p in (run/'configs').glob('*.json')}
    if set(paths) != set(expected):
        raise ValueError(f'Full 30-seed design required: {len(expected)} configs, found {len(paths)}; '
                         f'missing {len(set(expected)-set(paths))}, extra {len(set(paths)-set(expected))}.')
    configs = []
    for name, specification in sorted(expected.items()):
        config = read(paths[name])
        changed = sorted(key for key in set(config) | set(specification)
                         if key != 'training_device' and
                         (key not in config or key not in specification or config[key] != specification[key]))
        if changed:
            raise ValueError(f'Changed scientific configuration {name}: {changed}')
        if config.get('training_device') not in ('cpu', 'mps'):
            raise ValueError(f'Unsupported training device: {name}')
        job = run/'jobs'/name
        if read(job/'config.json') != config or read(job/'done.json')['config_sha256'] != digest(config):
            raise ValueError(f'Incomplete or changed job: {name}')
        configs.append(config)
    backends = {c['training_device'] for c in configs if c.get('kind') != 'grounding'}
    if len(backends) != 1:
        raise ValueError('Mixed training backends require stratified analysis, not a combined figure.')
    return configs


def verify_diagnostics(run, diagnostics):
    summary = read(diagnostics/'summary.json')
    precision = read(diagnostics/'identity_precision.json')
    for name, document in [('summary.json', summary), ('identity_precision.json', precision)]:
        if Path(document.get('source_run', '')).resolve() != run:
            raise ValueError(f'{name} is not explicitly linked to this run. Recompute diagnostics from this run.')
        hashes = document.get('source_hashes', {})
        checkpoints = {str(Path(p).resolve()): value for p, value in hashes.items() if Path(p).suffix == '.pt'}
        expected = {str((run/'jobs'/f'E1_p9_baseline_s{seed:02d}'/'classify.pt').resolve()) for seed in range(30)}
        if name == 'summary.json':
            expected |= {str((run/'jobs'/f'E1_{condition}_s{seed:02d}'/'classify.pt').resolve())
                         for condition in ('p27_fixed', 'p27_dilated') for seed in range(30)}
            expected |= {str((run/'jobs'/f'E2_intact_center_only_s{seed:02d}'/'classify.pt').resolve()) for seed in range(30)}
        if set(checkpoints) != expected:
            raise ValueError(f'{name}: incomplete or unexpected checkpoint provenance')
        for path, expected_hash in checkpoints.items():
            if not Path(path).is_file() or sha(path) != expected_hash:
                raise ValueError(f'Diagnostics checkpoint changed: {path}')
    if summary['n_identity_networks'] != 30 or precision['n'] != 30:
        raise ValueError('Diagnostics must include all 30 seeds.')
    for name in ('identity_per_seed.json', 'identity_precision.json'):
        rows = read(diagnostics/name)
        if isinstance(rows, dict):
            rows = rows['records']
        if sorted(row['seed'] for row in rows) != list(range(30)):
            raise ValueError(f'Incomplete seed set in {name}')
    return summary


def export(run, analysis, diagnostics, output):
    run, analysis, diagnostics, output = (p.resolve() for p in (run, analysis, diagnostics, output))
    if output.exists():
        raise ValueError('Choose a new output directory; completed evidence is never overwritten.')
    configs = complete_configs(run)
    diag_summary = verify_diagnostics(run, diagnostics)
    decoder_paths = []
    for condition in ('p9_baseline', 'p27_fixed'):
        for seed in range(30):
            name = f'E1_{condition}_s{seed:02d}'
            path = analysis/'raw_decoding'/f'{name}.json'
            row = read(path)
            if (row['id'], row['condition'], row['seed']) != (name, condition, seed):
                raise ValueError(f'Raw-decoder identity mismatch: {path}')
            if row['config_sha256'] != sha(run/'configs'/f'{name}.json'):
                raise ValueError(f'Raw decoding was computed for a different configuration: {path}')
            if sorted(point['additional_pixel_noise'] for point in row['rows']) != [0., .02, .05]:
                raise ValueError(f'Incomplete raw-decoder noise conditions: {path}')
            decoder_paths.append(path)
    decoder_summary = read(analysis/'raw_decoding/summary.json')
    prepared_hashes = [value for path, value in diag_summary['source_hashes'].items()
                       if Path(path).name == 'manifest.json' and Path(path).parent.name == 'prepared']
    if decoder_summary['source_data_manifest_sha256'] not in prepared_hashes:
        raise ValueError('Raw decoding and checkpoint diagnostics use different prepared data manifests.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=output.name+'.partial-', dir=output.parent) as temporary:
        out = Path(temporary)/'bundle'; out.mkdir()
        destination = out/'source_data/original_model_records.jsonl.gz'
        destination.parent.mkdir(parents=True)
        files, counts, total = {}, Counter(), 0
        with destination.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as stream:
            for config in configs:
                if config.get('kind') == 'grounding':
                    continue
                for mode in config.get('models', ['untrained', 'classify', 'regress', 'shuffled']):
                    relative = f"jobs/{config['id']}/{mode}.json"
                    path = run/relative
                    record = read(path)
                    if record['config'] != config or record['seed'] != config['seed'] or record['mode'] != mode:
                        raise ValueError(f'Model record/config mismatch: {relative}')
                    row = compact(record, config, relative)
                    stream.write((json.dumps(row, separators=(',', ':'), allow_nan=False)+'\n').encode())
                    files[relative] = dict(sha256=sha(path), source_bytes=path.stat().st_size)
                    total += 1; counts[config['stage']] += 1
        if total != 6870:
            raise ValueError(f'Expected 6870 model records, got {total}')
        # Recompute the two stage summaries consumed by final paper figures.
        # A temporary analysis view points only at this run's raw inputs.
        stage_view = Path(temporary)/'stage_view'; stage_view.mkdir()
        (stage_view/'configs').symlink_to(run/'configs', target_is_directory=True)
        (stage_view/'jobs').symlink_to(run/'jobs', target_is_directory=True)
        from revision.aggregate import aggregate
        aggregate(stage_view, 'E5b'); aggregate(stage_view, 'E5f')
        published = out/'code/published_results'
        for stage in ('E5b', 'E5f'):
            path = stage_view/'analysis'/f'{stage}.json'
            record = read(path)
            if record.get('missing') or record.get('status') == 'missing':
                raise ValueError(f'Incomplete freshly recomputed {stage} summary')
            target = published/'stages'/path.name; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        for path in decoder_paths + [analysis/'raw_decoding/summary.json']:
            target = published/'raw_decoding'/path.name; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        diag_out = out/'code/reproducibility/scale_diagnostics'; diag_out.mkdir(parents=True)
        names = ('protocol.json', 'precision_protocol.json', 'summary.json', 'frozen_sweep_per_seed.json',
                 'padding_per_seed.json', 'identity_per_seed.json', 'identity_precision.json')
        for name in names:
            shutil.copy2(diagnostics/name, diag_out/name)
        write(published/'manifest.json', dict(source_run=str(run),
            files={str(p.relative_to(published)): sha(p) for p in sorted(published.rglob('*')) if p.is_file()}))
        write(diag_out/'manifest.json', dict(source_run=str(run),
            sha256={p.name: sha(p) for p in sorted(diag_out.iterdir()) if p.is_file()}))
        manifest = dict(schema_version=2, source_run=str(run), source_analysis=str(analysis),
            source_diagnostics=str(diagnostics), records=total, stage_counts=dict(counts), files=files,
            description='Newly generated per-model measurements; no packaged outcome table was read.',
            omitted=['epoch curves', 'unused spatial profile arrays and ROI indices', 'repeated runtime metadata'],
            export_sha256=sha(destination), export_bytes=destination.stat().st_size,
            bundle_input_sha256={str(p.relative_to(out)): sha(p) for p in sorted(out.rglob('*')) if p.is_file()})
        write(out/'source_data/original_model_records_manifest.json', manifest)
        out.rename(output)
    return dict(records=total, stage_counts=dict(counts), output=str(output), source_run=str(run))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'analysis', 'diagnostics', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.run, args.analysis, args.diagnostics, args.output), indent=2))


if __name__ == '__main__':
    main()
