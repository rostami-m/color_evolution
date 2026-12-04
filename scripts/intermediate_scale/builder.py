"""Freeze the 15/21/45-pixel ten-seed pilot; preserve all prior study artifacts."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A changed design needs a new run; even partially written files are retained.
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def build(runtime, run, data_dir, protocol, python=None):
    runtime, run, data_dir, protocol = map(lambda p: Path(p).resolve(),
                                          (runtime, run, data_dir, protocol))
    # Resolving a venv's interpreter symlink can silently select the base
    # interpreter and lose its installed dependencies; preserve its entry path.
    python = os.path.abspath(python or sys.executable)
    if (run / 'manifest.json').exists() or (run / 'freeze.json').exists():
        raise FileExistsError('Frozen run already exists; use a new output directory.')
    if not (runtime / 'revision' / 'experiments.py').is_file():
        raise FileNotFoundError('Runtime must contain revision/experiments.py.')
    design = json.loads(protocol.read_text())
    frozen = datetime.fromisoformat(design['frozen_at_utc'].replace('Z', '+00:00'))
    if frozen.tzinfo is None or frozen > datetime.now(timezone.utc):
        raise ValueError('Protocol must have a prior, timezone-aware frozen_at_utc.')
    if design.get('study') != 'multi_size_center_surround_pilot':
        raise ValueError('This builder requires the new multi-size pilot protocol.')
    expected = dict(seeds=list(range(10)), patch_sizes=[15, 21, 45],
                    target_sizes={'15': 5, '21': 7, '45': 15},
                    dilation=1, noise='iid', models=['untrained', 'classify', 'regress', 'shuffled'],
                    n_train=4000, n_validation=800, n_test=1000, epochs=80,
                    batch_size=128, training_device='mps', precision='float32',
                    probes=True, decode=True)
    if any(design['training'].get(k) != value for k, value in expected.items()):
        raise ValueError('Frozen training design differs from the fixed extension configuration.')
    if Path(design['inputs']['data_dir']).resolve() != data_dir:
        raise ValueError('Data directory differs from the protocol.')
    source_run = Path(design['inputs']['source_run'])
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
    if run == runtime or run in runtime.parents or run == data_dir or run in data_dir.parents:
        raise ValueError('Run directory must not replace runtime or data directories.')
    run.mkdir(parents=True, exist_ok=True)
    configs, jobs, templates = [], [], []
    # Interleave sizes to obtain timing observations across all three geometries
    # early, while leaving seeds, trial construction, and training unchanged.
    pending_configs = []
    for seed in expected['seeds']:
        for size in expected['patch_sizes']:
            condition = f'p{size}_fixed'
            ident = f'E1_{condition}_s{seed:02d}'
            config = dict(id=ident, stage='E1', condition=condition, seed=seed,
                          patch_size=size, dilation=1, noise='iid', n_train=4000,
                          n_validation=800, n_test=1000, epochs=80, batch_size=128,
                          models=['untrained', 'classify', 'regress', 'shuffled'],
                          probes=True, decode=True, training_device='mps')
            template = source_run/'configs'/f'E1_p27_fixed_s{seed:02d}.json'
            original = json.loads(template.read_text())
            original.setdefault('models', ['untrained', 'classify', 'regress', 'shuffled'])
            original.update(id=ident, condition=condition, patch_size=size)
            if original != config:
                raise ValueError(f'Unexpected configuration difference from {template}')
            templates.append(template)
            path = run / 'configs' / f'{ident}.json'
            pending_configs.append((path, config))
            configs.append(path)
            jobs.append(dict(id=ident, command=[python, '-m', 'revision.experiments',
                              '--config', str(path), '--output', str(run), '--data-dir', str(data_dir)],
                             depends_on=[], metadata=dict(stage='E1', condition=condition,
                                                           patch_size=size, seed=seed,
                                                           training_device='mps')))
    # Validate every condition against its prior matched seed before any config
    # is written, so a template mismatch cannot leave a partly frozen design.
    for path, config in pending_configs:
        write_json(path, config)
    write_json(run / 'manifest.json', jobs)
    write_json(run / 'source_hashes.json', scientific)
    # Full input hashes include prepared scenes, while resume checks can cheaply
    # verify their size/mtime and always rehash code, configs, and manifest files.
    script_paths = sorted(Path(__file__).resolve().parent.glob('*.py'))
    files = [protocol, *configs, *templates, run / 'manifest.json', run / 'source_hashes.json',
             *(runtime / p for p in scientific), *script_paths]
    provenance = dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
                      protocol=str(protocol), runtime=str(runtime), run=str(run),
                      data_dir=str(data_dir), python=python, jobs=30, records=120,
                      study=design['study'], patch_sizes=expected['patch_sizes'],
                      target_sizes=expected['target_sizes'], seeds=expected['seeds'],
                      environment=environment,
                      trained_models=90, initialization_controls=30,
                      files={str(p): sha256(p) for p in files},
                      prepared_data={str(p): dict(sha256=sha256(p), bytes=p.stat().st_size,
                                                  mtime_ns=p.stat().st_mtime_ns)
                                     for p in sorted(set(required_data))},
                      limits=dict(workers=4, cpu_cores=6, threads_per_worker=2,
                                  rss_gib_per_worker=4, mps_gib_per_worker=4,
                                  aggregate_reserved_memory_gib=32),
                      note='New exploratory pilot; original runs remain unchanged. '
                           'Targets are patch_size//3: 5, 7, and 15 pixels. '
                           'Only dilation1/iid-noise arms are trained. '
                           'Expansion requires a separate protocol; no significance-based stopping.')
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
