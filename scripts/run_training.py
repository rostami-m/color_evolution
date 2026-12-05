#!/usr/bin/env python3
"""Plan or sequentially reproduce the retained configurations with explicit resource caps."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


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
    p.add_argument('--execute', action='store_true', help='Without this flag, print the selected plan and do not train.')
    a = p.parse_args()
    if not 0 < a.cpu_cores or not 1 <= a.threads or not 0 < a.memory_gib:
        p.error('Resource limits must be positive.')
    output, code = a.output.resolve(), root/'code'
    if output == (root/'checkpoints').resolve() or (root/'checkpoints').resolve() in output.parents:
        p.error('Choose a fresh output directory outside retained checkpoints.')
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
        if not (path/'prepared/manifest.json').is_file():
            p.error(f'Missing prepared data for {part}: {path}')
    plan = dict(configurations=len(configs), model_records=sum(len(c['models']) for c in configs),
        scope=a.scope, device=a.device, cpu_cores=a.cpu_cores, threads=a.threads,
        memory_gib=a.memory_gib, partitions=parts, output=str(output), execute=a.execute,
        note='Original results used MPS float32; CPU retraining is a backend sensitivity, not bitwise reproduction.')
    print(json.dumps(plan, indent=2), flush=True)
    if not a.execute:
        return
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
    hashes = {str(f.relative_to(code)): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in sorted((code/'revision').glob('*.py'))}
    frozen = output/'source_hashes.json'
    if frozen.exists() and json.loads(frozen.read_text()) != hashes:
        raise ValueError('Scientific code changed; choose a new output directory.')
    frozen.write_text(json.dumps(hashes, indent=2) + '\n')
    command = [sys.executable, '-m', 'revision.queue', 'run', '--output', str(output/'queue'),
        '--manifest', str(manifest), '--workdir', str(code), '--threads', str(a.threads),
        '--cpu-cores', str(a.cpu_cores), '--memory-gib', str(a.memory_gib)]
    if a.device == 'mps':
        command.append('--gpu')
    subprocess.run(command, cwd=code, check=True)


if __name__ == '__main__':
    main()
