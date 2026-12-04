"""Freeze fresh-seed, five-size confirmation without reusing historical outcomes."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys

SIZES = [9, 15, 21, 27, 45]
SEEDS = list(range(30, 50))
MODES = ['untrained', 'classify', 'regress', 'shuffled']


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def historical_config_index(source_run, pilot_run, seeds):
    """Reject seed reuse across either prior cohort, before writing new configs."""
    index = {}
    for root in (source_run, pilot_run):
        paths = sorted((Path(root) / 'configs').glob('*.json'))
        if not paths:
            raise ValueError(f'Historical configuration index is missing: {root}')
        for path in paths:
            record = json.loads(path.read_text())
            if record.get('seed') in seeds:
                raise ValueError(f'Confirmation seed was already used: {path}')
            index[str(path)] = dict(sha256=sha256(path), seed=record.get('seed'))
    return index


def build(runtime, run, data_dir, protocol, python=None):
    runtime, run, data_dir, protocol = map(lambda p: Path(p).resolve(),
                                          (runtime, run, data_dir, protocol))
    # Preserve the virtual-environment invocation; do not resolve its symlink.
    python = os.path.abspath(python or sys.executable)
    if (run / 'manifest.json').exists() or (run / 'freeze.json').exists():
        raise FileExistsError('Frozen run already exists; use a new output directory.')
    if not (runtime / 'revision' / 'experiments.py').is_file():
        raise FileNotFoundError('Runtime must contain revision/experiments.py.')
    design = json.loads(protocol.read_text())
    frozen = datetime.fromisoformat(design['frozen_at_utc'].replace('Z', '+00:00'))
    if frozen.tzinfo is None or frozen > datetime.now(timezone.utc):
        raise ValueError('Protocol must have a prior, timezone-aware frozen_at_utc.')
    if design.get('study') != 'scale_fresh_seed_confirmation':
        raise ValueError('This builder requires the fresh-seed confirmation protocol.')
    expected = dict(seeds=SEEDS, patch_sizes=SIZES,
                    target_sizes={str(s): s // 3 for s in SIZES},
                    dilation=1, noise='iid', models=MODES,
                    n_train=4000, n_validation=800, n_test=1000, epochs=80,
                    batch_size=128, training_device='mps', precision='float32',
                    probes=True, decode=True)
    if any(design['training'].get(k) != value for k, value in expected.items()):
        raise ValueError('Frozen training design differs from the confirmation configuration.')
    if Path(design['inputs']['data_dir']).resolve() != data_dir:
        raise ValueError('Data directory differs from the protocol.')
    source_run = Path(design['inputs']['source_run']).resolve()
    pilot_run = Path(design['inputs']['pilot_run']).resolve()
    protected = (runtime, data_dir, source_run, pilot_run)
    if any(run == p or run in p.parents or p in run.parents for p in protected):
        raise ValueError('Run directory must be separate from runtime, data and historical runs.')
    history = historical_config_index(source_run, pilot_run, SEEDS)
    prior_environment = json.loads((source_run/'jobs'/'E1_p27_fixed_s00'/'provenance.json').read_text())
    environment = dict(python=platform.python_version(), torch=version('torch'),
                       numpy=version('numpy'), platform=platform.platform())
    if any(environment[k] != prior_environment[k] for k in environment):
        raise ValueError('Python/PyTorch/NumPy/platform differs from prior training; do not confound condition and environment.')
    prepared = data_dir / 'prepared'
    data_manifest = prepared / 'manifest.json'
    data_record = json.loads(data_manifest.read_text())
    if sha256(data_manifest) != design['inputs']['prepared_manifest_sha256']:
        raise ValueError('Prepared-data manifest differs from the protocol.')
    scientific = {str(p.relative_to(runtime)): sha256(p)
                  for p in sorted((runtime / 'revision').rglob('*.py'))}
    if scientific != design['scientific_source_sha256']:
        raise ValueError('Scientific runtime differs from the protocol.')
    required_data = [data_manifest, *(prepared / f'{s}_bank.npy'
                                     for s in ('train', 'validation', 'test'))]
    required_data += [prepared / f'{name}.npy'
                      for names in data_record['splits'].values() for name in names]
    if any(not p.is_file() for p in required_data):
        raise FileNotFoundError('Prepared scene files/banks are incomplete; no download is performed.')
    template = source_run/'configs'/'E1_p27_fixed_s00.json'
    if design['training'].get('template_config_sha256', sha256(template)) != sha256(template):
        raise ValueError('Scientific template checksum differs from protocol.')
    original = json.loads(template.read_text())
    original.setdefault('models', MODES)
    configs, jobs, pending_configs = [], [], []
    # Interleave all five geometries to obtain timing observations early.
    for seed in SEEDS:
        for size in SIZES:
            condition = f'p{size}_fixed'
            ident = f'E1_{condition}_s{seed:02d}'
            config = dict(id=ident, stage='E1', condition=condition, seed=seed,
                          patch_size=size, dilation=1, noise='iid', n_train=4000,
                          n_validation=800, n_test=1000, epochs=80, batch_size=128,
                          models=MODES, probes=True, decode=True, training_device='mps')
            normalized = dict(original, id=ident, condition=condition, patch_size=size, seed=seed)
            if normalized != config:
                raise ValueError(f'Unexpected configuration difference from {template}')
            path = run / 'configs' / f'{ident}.json'
            pending_configs.append((path, config))
            configs.append(path)
            jobs.append(dict(id=ident, command=[python, '-m', 'revision.experiments',
                              '--config', str(path), '--output', str(run), '--data-dir', str(data_dir)],
                             depends_on=[], metadata=dict(stage='E1', condition=condition,
                                                           patch_size=size, seed=seed,
                                                           training_device='mps')))
    # Validate the complete design before any config is written.
    run.mkdir(parents=True, exist_ok=True)
    for path, config in pending_configs:
        write_json(path, config)
    write_json(run / 'manifest.json', jobs)
    write_json(run / 'source_hashes.json', scientific)
    write_json(run / 'historical_config_index.json', history)
    script_paths = sorted(Path(__file__).resolve().parent.glob('*.py'))
    files = [protocol, *configs, template, run / 'manifest.json', run / 'source_hashes.json',
             run / 'historical_config_index.json',
             *(runtime / p for p in scientific), *script_paths]
    provenance = dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
                      protocol=str(protocol), runtime=str(runtime), run=str(run),
                      data_dir=str(data_dir), python=python, jobs=100, records=400,
                      study=design['study'], patch_sizes=SIZES,
                      target_sizes=expected['target_sizes'], seeds=SEEDS,
                      environment=environment, historical_runs=[str(source_run), str(pilot_run)],
                      trained_models=300, initialization_controls=100,
                      files={str(p): sha256(p) for p in files},
                      prepared_data={str(p): dict(sha256=sha256(p), bytes=p.stat().st_size,
                                                  mtime_ns=p.stat().st_mtime_ns)
                                     for p in sorted(set(required_data))},
                      limits=dict(workers=4, cpu_cores=6, threads_per_worker=2,
                                  rss_gib_per_worker=4, mps_gib_per_worker=4,
                                  aggregate_reserved_memory_gib=32),
                      note='Fresh-seed confirmation after observing the pilot; original and pilot runs remain unchanged. '
                           'Seeds30..49 absent from both historical configuration indexes. '
                           'All five sizes are trained anew; no old outcome rows are reused. '
                           'Targets are patch_size//3; only dilation1/iid-noise arms. '
                           'No outcome-based stopping or seed selection.')
    write_json(run / 'freeze.json', provenance)
    return provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('runtime', 'run', 'data-dir', 'protocol'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--python')
    a = p.parse_args()
    result = build(a.runtime, a.run, a.data_dir, a.protocol, a.python)
    print(json.dumps({k: result[k] for k in ('run', 'jobs', 'records', 'trained_models', 'limits')}, indent=2))


if __name__ == '__main__':
    main()
