#!/usr/bin/env python3
"""Regenerate the final paper's 12 figures and verify the packaged evidence.

Run from a checkout or an extracted source release after installing ./code:
    python scripts/reproduce_paper.py
    python scripts/reproduce_paper.py --output generated/another_paper_run

This is sequential CPU-only analysis and rendering, capped at two compute
threads. It needs no GPU, network access, or external hyperspectral scenes.
It verifies retained checkpoints and supporting tables, independently
recalculates mechanistic statistics from per-model records, and renders all
12 final figures. It does not retrain models or replay the entire historical
audit. See README.txt for raw-data acquisition and full retraining.

The output directory must not exist. Packaged inputs and published figures
are never replaced. Logs, validation records, regenerated analyses, and an
output/command manifest are saved alongside the figures. Numerical source
checks matter; PDF bytes can differ because of timestamps and library fonts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
THREADS = 2
REQUIRED_SCRIPTS = (
    'scripts/reproduce_paper.py',
    'scripts/verify_checkpoint_probes.py',
    'scripts/verify_supporting_tables.py',
    'scripts/reanalyze_mechanistic.py',
    'scripts/render_figures.py',
    'scripts/render_induction.py',
    'code/scripts/plot_illusion_guide.py',
    'code/scripts/plot_study.py',
    'paper/visual_guides/render_methods_foundations.py',
    'paper/visual_guides/render_methods_assays.py',
    'paper/visual_guides/render_results_overview.py',
)
FIGURES = {
    'illusion_guide': 'illusion',
    'methods_spectral': 'methods',
    'methods_geometry': 'methods',
    'methods_network': 'methods',
    'methods_opponency': 'methods',
    'methods_induction': 'methods',
    'methods_comparisons': 'methods',
    'methods_inference': 'methods',
    'results_overview': 'overview',
    'focused_size_context': 'sizes',
    'complete_size_sensitivity': 'sizes',
    'signed_induction': 'induction',
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def check_package() -> dict:
    """Check every declared input; reject traversal and untracked entry points."""
    manifest_path = ROOT / 'PACKAGE_SHA256.json'
    manifest = json.loads(manifest_path.read_text())
    files = manifest.get('files')
    if not isinstance(files, dict) or not files:
        raise ValueError('PACKAGE_SHA256.json must contain a nonempty files mapping.')
    missing_entries = [name for name in REQUIRED_SCRIPTS if name not in files]
    if missing_entries:
        raise ValueError('Release manifest does not include required final scripts: '
                         + ', '.join(missing_entries))
    failures = []
    for name, expected in files.items():
        path = (ROOT / name).resolve()
        if Path(name).is_absolute() or not path.is_relative_to(ROOT):
            raise ValueError(f'Unsafe package-manifest path: {name!r}')
        if not path.is_file():
            failures.append({'file': name, 'reason': 'missing'})
        elif digest(path) != expected:
            failures.append({'file': name, 'reason': 'SHA256 mismatch'})
    return {'status': 'failed' if failures else 'passed',
            'manifest_sha256': digest(manifest_path),
            'checked_files': len(files), 'failures': failures}


def source_outputs(output: Path) -> dict:
    """Record generated evidence and figures, excluding caches and this manifest."""
    return {str(path.relative_to(output)): {'sha256': digest(path),
                                           'bytes': path.stat().st_size}
            for path in sorted(output.rglob('*')) if path.is_file()
            and 'cache' not in path.relative_to(output).parts
            and path != output / 'reproduction_manifest.json'}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=ROOT / 'generated/paper',
                        help='New output directory (default: repository generated/paper).')
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error('Output already exists. Choose a new --output to protect prior results.')
    if ROOT.is_relative_to(output):
        parser.error('Output cannot be the repository or one of its parent directories.')
    if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / 'generated'):
        parser.error('Inside the repository, choose an output under generated/ to protect inputs.')
    missing = [name for name in ('numpy', 'scipy', 'torch', 'matplotlib')
               if importlib.util.find_spec(name) is None]
    if missing:
        parser.error('Missing dependencies: ' + ', '.join(missing)
                     + '. Install this release with: python -m pip install -e ./code')

    output.mkdir(parents=True)
    logs, checks = output / 'logs', output / 'source_validation'
    logs.mkdir()
    checks.mkdir()
    components, analysis = output / 'components', output / 'analysis'
    analysis.mkdir()
    figures = output / 'figures'
    state = {
        'status': 'running',
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'repository': str(ROOT), 'output': str(output),
        'python': sys.version, 'python_executable': sys.executable,
        'platform': platform.platform(),
        'packages': {name: importlib.metadata.version(name)
                     for name in ('numpy', 'scipy', 'torch', 'matplotlib')},
        'execution': {'device': 'cpu', 'compute_threads': THREADS,
                      'sequential': True, 'training': False,
                      'network_access_required': False,
                      'external_scenes_required': False},
        'scope': ('Retained checkpoint and table verification; independent mechanistic '
                  'statistical reanalysis; all 12 final paper figures. No retraining, '
                  'new experiments, or claim of repeating the entire historical audit.'),
        'steps': [],
    }
    env = dict(os.environ)
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'OMP_THREAD_LIMIT',
                'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS',
                'NUMEXPR_MAX_THREADS', 'BLIS_NUM_THREADS'):
        env[key] = str(THREADS)
    env.update(REVISION_THREADS=str(THREADS), CUDA_VISIBLE_DEVICES='',
               PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0',
               PYTHONOPTIMIZE='0',
               MPLBACKEND='Agg', MPLCONFIGDIR=str(output / 'cache/matplotlib'),
               XDG_CACHE_HOME=str(output / 'cache'),
               PYTHONPATH=str(ROOT / 'code'))
    started = time.monotonic()

    def persist() -> None:
        write_json(output / 'reproduction_manifest.json', state)

    def run(label: str, script: str, *arguments: str | Path) -> None:
        command = [sys.executable, str(ROOT / script), *map(str, arguments)]
        log = logs / f'{len(state["steps"]) + 1:02d}_{label}.log'
        step = {'name': label, 'command': command, 'working_directory': str(ROOT),
                'script_sha256': digest(ROOT / script),
                'log': str(log.relative_to(output)), 'status': 'running'}
        state['steps'].append(step)
        persist()
        print(f'[{len(state["steps"])}/9] {label}', flush=True)
        stamp = time.monotonic()
        with log.open('w') as stream:
            result = subprocess.run(command, cwd=ROOT, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT, check=False)
        step.update(returncode=result.returncode,
                    elapsed_seconds=round(time.monotonic() - stamp, 3),
                    status='passed' if result.returncode == 0 else 'failed')
        persist()
        if result.returncode:
            raise RuntimeError(f'{label} failed with exit code {result.returncode}; see {log}')

    try:
        before = check_package()
        write_json(checks / 'package_integrity_before.json', before)
        state['input_integrity'] = before
        if before['status'] != 'passed':
            raise RuntimeError('Package checksum verification failed; see '
                               'source_validation/package_integrity_before.json')

        run('checkpoints', 'scripts/verify_checkpoint_probes.py',
            '--output', checks / 'checkpoint_verification.json')
        run('supporting_tables', 'scripts/verify_supporting_tables.py',
            '--output', checks / 'supporting_table_verification.json')
        run('mechanistic_statistics', 'scripts/reanalyze_mechanistic.py',
            '--output', analysis / 'mechanistic_statistics')
        run('size_figures', 'scripts/render_figures.py',
            '--source', ROOT / 'source_data', '--output', components / 'sizes')
        run('illusion_guide', 'code/scripts/plot_illusion_guide.py',
            '--diagnostics', ROOT / 'code/reproducibility/scale_diagnostics',
            '--output', components / 'illusion')
        run('signed_induction', 'scripts/render_induction.py',
            '--analysis', analysis / 'mechanistic_statistics',
            '--output', components / 'induction')
        run('methods_foundations', 'paper/visual_guides/render_methods_foundations.py',
            '--output', components / 'methods')
        run('methods_assays', 'paper/visual_guides/render_methods_assays.py',
            '--output', components / 'methods')
        run('results_overview', 'paper/visual_guides/render_results_overview.py',
            '--source', ROOT, '--output', components / 'overview',
            '--validation', checks / 'results_overview')

        figures.mkdir()
        for name, component in FIGURES.items():
            for extension in ('pdf', 'png'):
                source = components / component / f'{name}.{extension}'
                if not source.is_file() or source.stat().st_size == 0:
                    raise RuntimeError(f'Required regenerated figure is missing or empty: {source}')
                shutil.copy2(source, figures / source.name)

        checkpoint = json.loads((checks / 'checkpoint_verification.json').read_text())
        supporting = json.loads((checks / 'supporting_table_verification.json').read_text())
        if checkpoint['status'] != 'passed' or supporting['status'] != 'passed':
            raise RuntimeError('A verification report did not pass despite successful exit status.')
        overview = json.loads((checks / 'results_overview/results_overview_validation.json').read_text())
        mechanistic = json.loads((analysis / 'mechanistic_statistics/original_claims.json').read_text())
        state['summary'] = {
            'figure_pdfs': len(FIGURES),
            'figure_names': list(FIGURES),
            'checkpoint_count': checkpoint['checkpoint_count'],
            'checkpoint_comparisons': checkpoint['comparisons'],
            'checkpoint_max_absolute_error': checkpoint['max_absolute_error'],
            'functional_records': supporting['first_layer_functional_records'],
            'retained_contrasts': supporting['retained_contrasts'],
            'complete_holm_families': supporting['complete_holm_families'],
            'mechanistic_per_model_records': mechanistic['records'],
            'mechanistic_seeds': mechanistic['seeds'],
            'results_overview_mean_checks': overview['n_checks'],
            'results_overview_maximum_discrepancy': overview['maximum_mean_discrepancy'],
        }
        after = check_package()
        write_json(checks / 'package_integrity_after.json', after)
        if after != before:
            raise RuntimeError('Packaged inputs changed during reproduction; see integrity reports.')
        state['input_files_unchanged'] = True
        state['status'] = 'passed'
    except (Exception, KeyboardInterrupt) as error:
        state['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        state['error'] = str(error) or 'Interrupted by user.'
        print(f'Reproduction {state["status"]}: {state["error"]}', file=sys.stderr)
    finally:
        state['finished_utc'] = datetime.now(timezone.utc).isoformat()
        state['elapsed_seconds'] = round(time.monotonic() - started, 3)
        state['outputs'] = source_outputs(output)
        persist()

    if state['status'] != 'passed':
        return 1
    print(f'Passed: 12 figure PDFs and verification records in {output}', flush=True)
    print(f'Command and output hashes: {output / "reproduction_manifest.json"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
