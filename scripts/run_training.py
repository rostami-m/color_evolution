#!/usr/bin/env python3
"""Plan or sequentially reproduce the retained configurations with explicit resource caps."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def frozen_data(data_dirs):
    """Identify the actual prepared inputs before a resumable run starts."""
    result, hashes = {}, {}
    protocol = Path(__file__).resolve().parents[1]/'protocol/scene_partitions.json'
    partitions = json.loads(protocol.read_text())['partitions']
    for part, directory in sorted(data_dirs.items()):
        prepared = directory / 'prepared'
        manifest = json.loads((prepared / 'manifest.json').read_text())
        expected = {split: [f'scene{scene}' for scene in scenes]
                    for split, scenes in partitions[part].items()}
        if manifest['splits'] != expected:
            raise ValueError(f'{part} scene allocation differs from the fixed design.')
        names = ['manifest.json', 'train_bank.npy', 'validation_bank.npy', 'test_bank.npy']
        names.extend(f'{name}.npy' for name in sorted({
            scene for scenes in manifest['splits'].values() for scene in scenes}))
        files = {}
        for name in names:
            path = prepared / name
            resolved = path.resolve()
            if resolved not in hashes:
                hashes[resolved] = file_sha256(path)
            files[name] = hashes[resolved]
        result[part] = dict(directory=str(directory), files_sha256=files)
    return result


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True, type=Path, help='Directory containing prepared/ for S0.')
    p.add_argument('--partition-data', type=Path, help='Directory containing S1/prepared, S2/prepared, S3/prepared for sensitivity reruns.')
    p.add_argument('--output', required=True, type=Path, help='New results directory; saved evidence is never overwritten.')
    p.add_argument('--scope', choices=['main', 'sensitivity', 'controls', 'all', 'everything'], default='main',
                   help='all = main+sensitivity; everything additionally includes the supporting padding/noise controls.')
    p.add_argument('--device', choices=['cpu', 'mps'], default='cpu')
    p.add_argument('--seeds', type=int, nargs='+', help='Optional smoke/diagnostic subset; omit for complete specified scope.')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--cpu-cores', type=float, default=1.5)
    p.add_argument('--memory-gib', type=float, default=4.)
    p.add_argument('--retry-failed', action='store_true', help='Retry failed jobs when resuming the same frozen run.')
    p.add_argument('--execute', action='store_true', help='Without this flag, print the selected plan and do not train.')
    a = p.parse_args()
    if not 0 < a.cpu_cores or not 1 <= a.threads or not 0 < a.memory_gib:
        p.error('Resource limits must be positive.')
    output, code = a.output.resolve(), root/'code'
    # An ancestor of an input tree is unsafe, as well as a path within it.
    protected = [root/name for name in ('checkpoints', 'supporting_checkpoints',
        'source_data', 'configs', 'code', 'protocol', 'paper', 'scripts', 'figures', '.git')]
    if output == root or output in root.parents or any(
            output == path.resolve() or path.resolve() in output.parents or output in path.resolve().parents
            for path in protected):
        p.error('Choose an output directory that does not overlap published code, configurations, or evidence.')
    kinds = ['main', 'sensitivity', 'controls'] if a.scope == 'everything' else ['main', 'sensitivity'] if a.scope == 'all' else [a.scope]
    configs = [json.loads(f.read_text()) for kind in kinds for f in sorted((root/'configs'/kind).glob('*.json'))]
    if a.seeds is not None:
        configs = [c for c in configs if c['seed'] in a.seeds]
    if not configs:
        p.error('No configurations selected.')
    parts = sorted({c['condition'].split('_')[0] for c in configs})
    if any(s != 'S0' for s in parts) and a.partition_data is None:
        p.error('Sensitivity partitions require --partition-data; use prepare_partitions.py first.')
    data_dirs = {s: a.data_dir.resolve() if s == 'S0' else (a.partition_data/s).resolve() for s in parts}
    for part, path in data_dirs.items():
        if output == path or path in output.parents or output in path.parents:
            p.error('Training output must not overlap the prepared-data directories.')
        if not (path/'prepared/manifest.json').is_file():
            p.error(f'Missing prepared data for {part}: {path}')
    plan = dict(configurations=len(configs), model_records=sum(len(c['models']) for c in configs),
        scope=a.scope, device=a.device, cpu_cores=a.cpu_cores, threads=a.threads,
        memory_gib=a.memory_gib, partitions=parts, output=str(output), execute=a.execute,
        note='Original results used MPS float32; CPU retraining is a backend sensitivity, not bitwise reproduction.')
    print(json.dumps(plan, indent=2), flush=True)
    if not a.execute:
        return
    # Do not combine completed jobs with changed banks on a resumed run.
    inputs = frozen_data(data_dirs)
    frozen_inputs = output/'prepared_data_hashes.json'
    if frozen_inputs.exists() and json.loads(frozen_inputs.read_text()) != inputs:
        raise ValueError('Prepared input data changed; choose a new run directory.')
    if output.exists() and not frozen_inputs.exists() and (output/'jobs').exists():
        raise ValueError('Existing jobs have no frozen prepared-data record; choose a new run directory.')
    hashes = {str(f.relative_to(code)): file_sha256(f)
              for f in sorted((code/'revision').glob('*.py'))}
    frozen = output/'source_hashes.json'
    if frozen.exists() and json.loads(frozen.read_text()) != hashes:
        raise ValueError('Scientific code changed; choose a new output directory.')
    jobs = []
    for config in configs:
        config['training_device'] = a.device
        path = output/'configs'/f"{config['id']}.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError(f'Changed configuration cannot reuse {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(config, indent=2) + '\n')
        part = config['condition'].split('_')[0]
        jobs.append(dict(id=config['id'], command=[sys.executable, '-m', 'revision.experiments',
            '--config', str(path), '--output', str(output), '--data-dir', str(data_dirs[part])],
            metadata=dict(stage='E1', condition=config['condition'], seed=config['seed'])))
    manifest = output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != jobs:
        raise ValueError('Changed job plan cannot reuse an existing output directory.')
    manifest.write_text(json.dumps(jobs, indent=2) + '\n')
    (output/'reproduction_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    frozen_inputs.write_text(json.dumps(inputs, indent=2) + '\n')
    frozen.write_text(json.dumps(hashes, indent=2) + '\n')
    command = [sys.executable, '-m', 'revision.queue', 'run', '--output', str(output/'queue'),
        '--manifest', str(manifest), '--workdir', str(code), '--threads', str(a.threads),
        '--cpu-cores', str(a.cpu_cores), '--memory-gib', str(a.memory_gib)]
    if a.device == 'mps':
        command.append('--gpu')
    if a.retry_failed:
        command.append('--retry-failed')
    subprocess.run(command, cwd=code, check=True)


if __name__ == '__main__':
    main()
