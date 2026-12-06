#!/usr/bin/env python3
"""Generate the paper's data from source spectra, then analyze and draw all figures.

Default: print the complete plan without downloading or training.
Add --execute to run it; --resume continues the same frozen workflow.
This trains every declared seed in both separate cohorts. It can take much
longer than reproduce_paper.py, which uses retained measurements and weights.
No published outcome tables or checkpoints are inputs to this workflow.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STAGES = (
    'prepare_data', 'prepare_partitions', 'size_training', 'mechanistic_design',
    'mechanistic_training', 'size_analysis', 'mechanistic_analysis',
    'mechanistic_diagnostics', 'mechanistic_export', 'mechanistic_statistics',
    'size_figures', 'induction_figure', 'illusion_guide', 'methods_foundations',
    'methods_assays', 'results_overview',
)
FIGURES = {
    'focused_size_context': 'size_figures',
    'complete_size_sensitivity': 'size_figures',
    'signed_induction': 'induction_figure', 'illusion_guide': 'illusion_guide',
    'methods_spectral': 'methods_foundations',
    'methods_geometry': 'methods_foundations',
    'methods_network': 'methods_foundations',
    'methods_opponency': 'methods_assays',
    'methods_induction': 'methods_assays',
    'methods_comparisons': 'methods_assays',
    'methods_inference': 'methods_assays', 'results_overview': 'results_overview',
}


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_hashes(paths):
    files = {}
    for path in paths:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f'Required generated artifact missing: {path}')
        entries = path.rglob('*') if path.is_dir() else [path]
        for entry in sorted(entries):
            if entry.is_file() and not any(x in entry.parts for x in
                    ('__pycache__', 'mpl_cache', '.pytest_cache')):
                files[str(entry.absolute())] = sha256(entry)
    if not files:
        raise ValueError('No generated artifacts found.')
    return files


def validate_hashes(files):
    for name, expected in files.items():
        path = Path(name)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'Frozen input/output changed: {path}; use a new workflow directory.')


def scientific_sources():
    paths = []
    for directory in ('scripts', 'code/revision', 'code/scripts',
                      'code/reproducibility/scale_diagnostics', 'paper/visual_guides'):
        paths.extend((ROOT / directory).rglob('*.py'))
    paths.append(ROOT / 'code/geometry_probes.py')
    paths.extend((ROOT / 'configs').rglob('*.json'))
    paths.extend((ROOT / 'protocol').rglob('*.json'))
    paths.extend(ROOT / 'code/reproducibility/scale_diagnostics' / name
                 for name in ('protocol.json', 'precision_protocol.json'))
    return {str(path.relative_to(ROOT)): sha256(path) for path in sorted(set(paths))}


def execution_environment():
    """Freeze package metadata without importing the numerical libraries."""
    packages = ('numpy', 'scipy', 'torch', 'scikit-learn', 'h5py', 'psutil', 'matplotlib')
    return dict(python_executable=str(Path(sys.executable).resolve()),
                python_prefix=sys.prefix, python_version=sys.version,
                platform=platform.platform(), machine=platform.machine(),
                package_versions={name: metadata.version(name) for name in packages})


class RequestedStop(Exception):
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, required=True,
                        help='Source data directory: download into foster/, prepare into prepared/.')
    parser.add_argument('--output', type=Path, required=True,
                        help='New workflow directory, separate from data and packaged evidence.')
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    parser.add_argument('--threads', type=int, default=2,
                        help='Training-worker compute threads; post-run analysis uses at most two.')
    parser.add_argument('--cpu-cores', type=float, default=1.5)
    parser.add_argument('--memory-gib', type=float, default=4.)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Resume only unchanged inputs, code and completed stages.')
    parser.add_argument('--retry-failed', action='store_true', help='Retry failed training jobs on resume.')
    parser.add_argument('--stop-after', choices=STAGES,
                        help='Stop after this stage; incomplete work is never reported as a full reproduction.')
    args = parser.parse_args()
    if args.threads < 1 or args.cpu_cores <= 0 or args.memory_gib <= 0:
        parser.error('Resource limits must be positive.')
    if (args.resume or args.retry_failed) and not args.execute:
        parser.error('--resume and --retry-failed require --execute.')
    data, output = args.data_dir.expanduser().resolve(), args.output.expanduser().resolve()
    for path in (data, output):
        if path == ROOT or ROOT.is_relative_to(path):
            parser.error('Data/output cannot be the repository or its ancestors.')
        if path.is_relative_to(ROOT) and path.relative_to(ROOT).parts[0] not in (
                'data', 'generated', 'new_runs', 'reruns'):
            parser.error('Inside the repository use data/, generated/, new_runs/ or reruns/.')
    if data.is_relative_to(output) or output.is_relative_to(data):
        parser.error('Data and workflow directories must not overlap.')

    fixed = dict(data_dir=str(data), output=str(output), device=args.device,
                 threads=args.threads, cpu_cores=args.cpu_cores,
                 memory_gib=args.memory_gib, size_seeds=list(range(60, 80)),
                 mechanistic_seeds=list(range(30)))
    plan = dict(**fixed, execute=args.execute, size_configurations=740,
                size_model_records=2960, mechanistic_model_records=6870,
                stages=list(STAGES), figures=list(FIGURES), analysis_compute_threads=2,
                outcome_inputs='Source spectra and newly trained models only; no retained outcomes.',
                note='Full cohort training, not the quick retained-evidence reproduction command. '
                     'CPU and MPS may yield different numbers. Cohorts are never pooled.')
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return 0
    if args.device == 'mps':
        import torch
        if not torch.backends.mps.is_available():
            parser.error('MPS requested but unavailable; select --device cpu.')
    if output.exists() and not args.resume:
        parser.error('Output already exists. Use --resume for this unchanged workflow, or a new path.')
    if args.resume and not (output / 'workflow.json').is_file():
        parser.error('--resume requires an existing workflow.json created by this command.')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'logs').mkdir(exist_ok=True)
    sources = scientific_sources()
    environment = execution_environment()
    state_file = output / 'workflow.json'
    state = json.loads(state_file.read_text()) if args.resume else dict(
        configuration=fixed, source_hashes=sources, execution_environment=environment, stages={},
        created_utc=datetime.now(timezone.utc).isoformat(), plan=plan)
    if state['configuration'] != fixed or state['source_hashes'] != sources:
        raise ValueError('Configuration or scientific source changed; choose a new workflow directory.')
    if state.get('execution_environment') != environment:
        raise ValueError('Execution environment changed or was not recorded; choose a new workflow directory.')
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'code'), REVISION_THREADS='2',
               CUDA_VISIBLE_DEVICES='', PYTHONOPTIMIZE='0', PYTHONDONTWRITEBYTECODE='1',
               MPLBACKEND='Agg', MPLCONFIGDIR=str(output / 'cache/matplotlib'),
               XDG_CACHE_HOME=str(output / 'cache'))
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
        env[name] = '2'
    for name in ('COLOR_RUN', 'COLOR_ANALYSIS', 'COLOR_BUNDLE', 'COLOR_FIGURES', 'COLOR_DATA'):
        env.pop(name, None)

    def save():
        state['updated_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(state_file, state)

    def command(script, *values):
        return [sys.executable, str(ROOT / script), *map(str, values)]

    def module(name, *values):
        return [sys.executable, '-m', name, *map(str, values)]

    def stage(name, commands, artifacts, *, replace_on_retry=(), setup=None, check=None):
        if sources != scientific_sources():
            raise ValueError('Scientific source changed while running; use a new workflow directory.')
        if environment != execution_environment():
            raise ValueError('Execution environment changed while running; use a new workflow directory.')
        if name in ('size_training', 'mechanistic_training', 'size_analysis', 'mechanistic_analysis'):
            for dependency in ('prepare_data', 'prepare_partitions'):
                validate_hashes(state['stages'][dependency]['artifact_hashes'])
        previous = state['stages'].get(name)
        if previous and previous['status'] == 'completed':
            validate_hashes(previous['artifact_hashes'])
            print(f'{name}: verified completed stage', flush=True)
        else:
            # Only derived outputs owned by this stage are archived on retry.
            # Training queues retain their checkpoints and resume in place.
            if previous:
                for path in replace_on_retry:
                    if path.exists():
                        destination = output / 'failed_attempts' / name / str(time.time_ns())
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(path), destination)
            record = dict(status='running', commands=commands,
                          started_utc=datetime.now(timezone.utc).isoformat())
            state['stages'][name] = record
            state['active_stage'] = name
            save()
            stamp = time.monotonic()
            try:
                if setup:
                    setup()
                for number, argv in enumerate(commands, 1):
                    log = output / 'logs' / f'{name}_{number:02d}.log'
                    print(f'{name}: command {number}/{len(commands)}; log {log}', flush=True)
                    with log.open('a') as stream:
                        subprocess.run(argv, cwd=ROOT, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT, check=True)
                if check:
                    check()
                record['artifact_hashes'] = file_hashes(artifacts)
                record['status'] = 'completed'
            except BaseException as error:
                record.update(status='failed', error=f'{type(error).__name__}: {error}')
                raise
            finally:
                record['elapsed_seconds'] = round(time.monotonic() - stamp, 3)
                save()
        if args.stop_after == name:
            raise RequestedStop(name)

    def complete_queue(run):
        manifest = json.loads((run / 'manifest.json').read_text())
        status = json.loads((run / 'queue/status.json').read_text())
        if status['queue_state'] != 'completed' or set(status['jobs']) != {j['id'] for j in manifest}:
            raise ValueError(f'Incomplete queue: {run}')
        if any(row['status'] != 'completed' for row in status['jobs'].values()):
            raise ValueError(f'Failed or missing job: {run}')

    def check_raw_provenance():
        manifest = json.loads((data / 'prepared/manifest.json').read_text())
        records = {record['scene']: record for record in manifest['scenes']}
        if set(records) != {f'scene{i}' for i in range(1, 9)}:
            raise ValueError('Prepared data must identify all eight source scenes.')
        for name, record in records.items():
            path = data / 'foster' / f'{name}.mat'
            if not path.is_file() or sha256(path) != record['raw_sha256']:
                raise ValueError(f'Prepared data do not match the raw source scene: {path}; '
                                 'supply the matching source or rebuild in a new data directory.')

    size_run, mech_run = output / 'runs/sizes', output / 'runs/mechanistic'
    partitions = output / 'partitions'
    size_analysis, mech_analysis = output / 'analysis/sizes', output / 'analysis/mechanistic'
    diagnostics = output / 'analysis/diagnostics'
    bundle, statistics = output / 'data/mechanistic', output / 'analysis/mechanistic_statistics'
    components = output / 'figure_components'
    retry = ['--retry-failed'] if args.retry_failed else []

    with (output / '.workflow.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state.update(status='running', active_stage=None)
        save()
        try:
            stage('prepare_data', [module('revision.prepare_data', '--data-dir', data)],
                  [data / 'prepared', *[data / 'foster' / f'scene{i}.mat' for i in range(1, 9)]],
                  check=check_raw_provenance)
            stage('prepare_partitions', [command('scripts/prepare_partitions.py',
                  '--data-dir', data, '--output', partitions)], [partitions],
                  replace_on_retry=[partitions])
            stage('size_training', [command('scripts/run_training.py', '--data-dir', data,
                  '--partition-data', partitions, '--output', size_run, '--scope', 'everything',
                  '--device', args.device, '--threads', args.threads, '--cpu-cores', args.cpu_cores,
                  '--memory-gib', args.memory_gib, '--execute', *retry)],
                  [size_run / 'configs', size_run / 'jobs', size_run / 'manifest.json'],
                  check=lambda: complete_queue(size_run))
            stage('mechanistic_design', [module('revision.build_queue', '--project', ROOT / 'code',
                  '--data-dir', data, '--output', mech_run, '--backend', args.device, '--seeds', 30)],
                  [mech_run / name for name in ('configs', 'manifest.json', 'source_hashes.json', 'design.json')],
                  replace_on_retry=[mech_run])
            gpu = ['--gpu'] if args.device == 'mps' else []
            stage('mechanistic_training', [module('revision.queue', 'run', '--output', mech_run / 'queue',
                  '--manifest', mech_run / 'manifest.json', '--workdir', ROOT / 'code',
                  '--threads', args.threads, '--cpu-cores', args.cpu_cores,
                  '--memory-gib', args.memory_gib, *gpu, *retry)], [mech_run / 'jobs', mech_run / 'analysis'],
                  check=lambda: complete_queue(mech_run))
            stage('size_analysis', [command('scripts/reanalyze_focused_run.py', '--run', size_run,
                  '--data-dir', data, '--output', size_analysis, '--scope', 'everything',
                  '--require-complete-contrasts')], [size_analysis / 'source_data'],
                  replace_on_retry=[size_analysis])
            stage('mechanistic_analysis', [command('code/scripts/reanalyze.py', '--run', mech_run,
                  '--output', mech_analysis, '--data-dir', data, '--raw-decoding')], [mech_analysis],
                  replace_on_retry=[mech_analysis])

            def copy_protocols():
                diagnostics.mkdir(parents=True)
                for name in ('protocol.json', 'precision_protocol.json'):
                    shutil.copy2(ROOT / 'code/reproducibility/scale_diagnostics' / name, diagnostics / name)

            stage('mechanistic_diagnostics', [command('code/reproducibility/scale_diagnostics/' + script,
                  '--run', mech_run, '--runtime', ROOT / 'code', '--data-dir', data, '--output', diagnostics)
                  for script in ('run_scale_diagnostics.py', 'check_identity_precision.py')],
                  [diagnostics], replace_on_retry=[diagnostics], setup=copy_protocols)
            stage('mechanistic_export', [command('scripts/export_mechanistic_run.py', '--run', mech_run,
                  '--analysis', mech_analysis, '--diagnostics', diagnostics, '--output', bundle)],
                  [bundle], replace_on_retry=[bundle])
            stage('mechanistic_statistics', [command('scripts/reanalyze_mechanistic.py', '--source', bundle,
                  '--output', statistics)], [statistics], replace_on_retry=[statistics])
            figure_commands = {
                'size_figures': command('scripts/render_figures.py', '--source', size_analysis / 'source_data'),
                'induction_figure': command('scripts/render_induction.py', '--source', bundle, '--analysis', statistics),
                'illusion_guide': command('code/scripts/plot_illusion_guide.py', '--diagnostics', diagnostics),
                'methods_foundations': command('paper/visual_guides/render_methods_foundations.py',
                                              '--prepared-data', data / 'prepared'),
                'methods_assays': command('paper/visual_guides/render_methods_assays.py'),
                'results_overview': command('paper/visual_guides/render_results_overview.py',
                    '--focused-source', size_analysis / 'source_data', '--mechanistic-source', bundle,
                    '--validation', components / 'results_overview/validation'),
            }
            for name, argv in figure_commands.items():
                destination = components / name
                stage(name, [argv + ['--output', str(destination)]], [destination],
                      replace_on_retry=[destination])
            figures = output / 'figures'
            figures.mkdir(exist_ok=True)
            for name, component in FIGURES.items():
                for suffix in ('.pdf', '.png'):
                    source = components / component / (name + suffix)
                    if not source.is_file() or source.stat().st_size == 0:
                        raise ValueError(f'Missing generated figure: {source}')
                    shutil.copy2(source, figures / source.name)
            if sources != scientific_sources():
                raise ValueError('Scientific source changed while running; reproduction is not complete.')
            if environment != execution_environment():
                raise ValueError('Execution environment changed while running; reproduction is not complete.')
            for record in state['stages'].values():
                validate_hashes(record['artifact_hashes'])
            state.update(status='completed', active_stage=None, figures=file_hashes([figures]),
                         data_products={'size_measurements': str(size_analysis / 'source_data'),
                                        'mechanistic_records': str(bundle),
                                        'mechanistic_statistics': str(statistics),
                                        'diagnostics': str(diagnostics)})
        except RequestedStop as stop:
            state.update(status='stopped_after_requested_stage', active_stage=None, stopped_after=str(stop))
        except BaseException as error:
            state.update(status='failed', error=f'{type(error).__name__}: {error}')
            save()
            raise
        finally:
            save()
    print(f"Workflow {state['status']}; provenance and commands: {state_file}", flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
