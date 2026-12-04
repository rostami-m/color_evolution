#!/usr/bin/env python3
"""Completion audit for the frozen five-size fresh-seed confirmation.

Run before either native or frozen-checkpoint analysis. Incomplete/invalid runs
produce no audit file. This audit script is included in the pretraining source freeze.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

MODES = ('untrained', 'classify', 'regress', 'shuffled')
SIZES = (9, 15, 21, 27, 45)
SEEDS = tuple(range(30, 50))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def config_digest(config):
    # Exactly revision.common.digest, not the raw JSON file checksum.
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_done(done, config):
    require(done.get('status') == 'complete', 'Job completion marker is not complete')
    require(done.get('config_sha256') == config_digest(config), 'Completion configuration digest differs')
    require(done.get('models') == list(MODES), 'Completion marker does not include all four modes')


def check_record(row, config, mode, null):
    require(row.get('config') == config, 'Result configuration differs from frozen configuration')
    require(row.get('mode') == mode and row.get('seed') == config['seed'], 'Result mode/seed mismatch')
    expected_device = 'cpu_initialization' if mode == 'untrained' else 'mps'
    require(row.get('training_device') == expected_device, 'Result training backend differs')
    require(row.get('analysis_device') == 'cpu' and row.get('precision') == 'float32',
            'Result analysis backend or precision differs')
    curve = row.get('learning_curve')
    if mode == 'untrained':
        require(curve == [], 'Initialization control has a training curve')
    else:
        require(isinstance(curve, list) and len(curve) == 80, 'Training curve is incomplete')
        require([point.get('epoch') for point in curve] == list(range(1, 81)),
                'Training epochs are missing, duplicated, or reordered')
        require(all(isinstance(point.get('loss'), (int, float)) and math.isfinite(point['loss'])
                    for point in curve), 'Nonfinite training loss')
    metrics = row.get('metrics', {})
    require(metrics.get('null_threshold') == null['threshold'], 'Normalized null threshold changed')
    require(metrics.get('legacy', {}).get('threshold') == null['legacy_threshold'],
            'Amplitude-based null threshold changed')
    require(metrics.get('n_filters') == 8, 'Unexpected first-layer filter count')


def check_checkpoint(checkpoint, config, mode, reference_initial, torch):
    require(checkpoint.get('config') == config and checkpoint.get('mode') == mode,
            'Checkpoint configuration or mode mismatch')
    initial = checkpoint.get('initial_state_dict', {})
    state = checkpoint.get('state_dict', {})
    require(set(initial) == set(reference_initial) == set(state) and bool(state),
            'Checkpoint tensor keys differ from expected same-seed initialization')
    for key in reference_initial:
        require(torch.is_tensor(initial[key]) and torch.is_tensor(state[key]), 'Nontensor checkpoint state')
        require(initial[key].dtype == torch.float32 and state[key].dtype == torch.float32,
                'Checkpoint tensor precision differs')
        require(torch.equal(initial[key], reference_initial[key]),
                f'Initialization differs from deterministically regenerated same-seed/mode model: {key}')
        require(state[key].shape == initial[key].shape and bool(torch.isfinite(state[key]).all()),
                f'Invalid final tensor: {key}')
        if mode == 'untrained':
            require(torch.equal(state[key], initial[key]), 'Initialization control weights were changed')


def audit(run, runtime, output=None):
    run, runtime = Path(run).resolve(), Path(runtime).resolve()
    output = Path(output).resolve() if output else run / 'completion_audit.json'
    require(not output.exists(), 'Audit output already exists; retain it or choose a new output path')
    scripts = runtime / 'scripts' / 'scale_confirmation'
    sys.path.insert(0, str(scripts))
    from queue_runner import verify_freeze
    freeze = verify_freeze(run, runtime)
    hashes = {**freeze['files'], str(run / 'freeze.json'): sha256(run / 'freeze.json')}

    def read(path):
        path = Path(path).resolve()
        hashes[str(path)] = sha256(path)
        return json.loads(path.read_text())

    design = read(freeze['protocol'])
    require(design.get('study') == 'scale_fresh_seed_confirmation', 'Unexpected study')
    require(design['training']['patch_sizes'] == list(SIZES) and design['training']['seeds'] == list(SEEDS),
            'Frozen confirmation scope differs')
    source = Path(design['inputs']['source_run']).resolve()
    pilot = Path(design['inputs']['pilot_run']).resolve()
    from builder import historical_config_index
    require(historical_config_index(source, pilot, SEEDS) == read(run / 'historical_config_index.json'),
            'Historical configuration index changed since the pretraining freeze')
    require(not (output == source or source in output.parents or output == runtime or runtime in output.parents or output == pilot or pilot in output.parents),
            'Audit output must not modify historical data or frozen code')
    manifest = read(run / 'manifest.json')
    planned = {f'E1_p{size}_fixed_s{seed:02d}' for seed in SEEDS for size in SIZES}
    require(len(manifest) == 100 and {job['id'] for job in manifest} == planned,
            'Manifest does not contain exactly the 100 planned jobs')
    require({p.stem for p in (run / 'configs').glob('*.json')} == planned, 'Extra or missing frozen configurations')
    require({p.name for p in (run / 'jobs').iterdir() if p.is_dir()} == planned, 'Extra or missing job directories')
    configs, missing = {}, []
    for ident in sorted(planned):
        config_path = run / 'configs' / f'{ident}.json'
        cfg = read(config_path)
        require(cfg.get('id') == ident and cfg.get('patch_size') in SIZES and cfg.get('seed') in SEEDS,
                f'Unexpected configuration identity: {ident}')
        require(ident == f"E1_p{cfg['patch_size']}_fixed_s{cfg['seed']:02d}", 'Configuration ID does not encode size/seed')
        require(cfg.get('models') == list(MODES), 'Frozen mode list changed')
        configs[ident] = cfg
        for name in ('done.json', 'trial_metadata.json', 'provenance.json', 'config.json',
                     *(f'{mode}.{extension}' for mode in MODES for extension in ('json', 'pt'))):
            path = run / 'jobs' / ident / name
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(str(path))
    require(not missing, f'Incomplete confirmation: {len(missing)} required nonempty artifacts missing; '
            'no completion audit written. First missing paths: ' + '; '.join(missing[:8]))

    original_null = read(source / 'nulls' / 'k8-b4.json')
    current_null = read(run / 'nulls' / 'k8-b4.json')
    require(current_null == original_null, 'New null calibration differs from original calibration')
    import torch
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    sys.path.insert(0, str(runtime))
    from revision.models import make_model
    reference_initial, reference_metadata = {}, {}
    passed = []
    for ident, config in configs.items():
        job = run / 'jobs' / ident
        check_done(read(job / 'done.json'), config)
        require(read(job / 'config.json') == config, 'Worker configuration differs')
        metadata = read(job / 'trial_metadata.json')
        reference_metadata.setdefault(config['seed'], metadata)
        require(metadata == reference_metadata[config['seed']],
                f'Trial metadata differs across fresh same-seed sizes: {ident}')
        provenance = read(job / 'provenance.json')
        require(provenance.get('config_sha256') == config_digest(config), 'Provenance configuration differs')
        require(provenance.get('source_sha256') == design['scientific_source_sha256'], 'Worker scientific source differs')
        require(provenance.get('device') == 'mps' and provenance.get('analysis_device') == 'cpu', 'Worker backend differs')
        require(all(provenance.get(k) == v for k, v in freeze['environment'].items()), 'Worker environment differs')
        for mode in MODES:
            row = read(job / f'{mode}.json')
            check_record(row, config, mode, original_null)
            checkpoint_path = job / f'{mode}.pt'
            hashes[str(checkpoint_path)] = sha256(checkpoint_path)
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
            key = (config['seed'], mode)
            if key not in reference_initial:
                objective = 'regress' if mode == 'regress' else 'classify'
                reference_initial[key] = make_model(config, config['seed'], objective).state_dict()
            check_checkpoint(checkpoint, config, mode, reference_initial[key], torch)
            passed.append(dict(job=ident, mode=mode, seed=config['seed'], patch_size=config['patch_size'],
                               configuration_digest=config_digest(config), checkpoint_sha256=hashes[str(checkpoint_path)]))
    # Recheck frozen sources after reading artifacts; no concurrent source edit
    # can silently be accepted between startup and successful completion.
    verify_freeze(run, runtime)
    hashes[str(Path(__file__).resolve())] = sha256(__file__)
    result = dict(status='passed', audited_at_utc=datetime.now(timezone.utc).isoformat(),
                  run=str(run), runtime=str(runtime), protocol=str(freeze['protocol']),
                  protocol_sha256=sha256(freeze['protocol']), trained_models=300, initialization_controls=100,
                  completed_jobs=100, model_json_records=400, model_checkpoints=400,
                  deterministically_regenerated_initializations=len(reference_initial),
                  check_counts=dict(frozen_input_audits=2, job_completion_records=100,
                                    model_record_validations=400, checkpoint_validations=400,
                                    matched_initial_state_dicts=400, matched_trial_metadata=100,
                                    full_null_calibration_matches=1),
                  null_threshold=original_null['threshold'], legacy_null_threshold=original_null['legacy_threshold'],
                  checks=['All frozen code/script/configuration/protocol files verified before and after audit.',
                          'Prepared data metadata checked; changed metadata triggers full hash verification.',
                          'Every planned job has a valid completion marker and all four result/checkpoint pairs.',
                          'Every trained result records all 80 epochs; initialization controls have empty curves and unchanged weights.',
                          'Result and checkpoint identities, configs, precision and expected backends match.',
                          'Full null calibration equals the original record, including all initialization scores.',
                          'All train/validation/test trial metadata agrees across all five fresh same-seed sizes.',
                          'Every initial tensor equals a deterministically regenerated same-seed/mode tensor; final tensors are finite.'],
                  per_model=passed, fresh_seeds=list(SEEDS), training_sizes=list(SIZES),
                  historical_seed_overlap=False,
                  source_files_sha256=hashes,
                  frozen_file_hashes=freeze['files'],
                  note='Frozen completion guard. No training, numerical-analysis change, or artifact modification performed.')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--runtime', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit(args.run, args.runtime, args.output)
    print(json.dumps({key: result[key] for key in ('status', 'completed_jobs', 'model_json_records',
                                                  'model_checkpoints', 'check_counts')}, indent=2))


if __name__ == '__main__':
    main()
