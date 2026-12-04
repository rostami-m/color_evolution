#!/usr/bin/env python3
"""Audit and analyze a completed independent historical follow-up cohort."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {'scale_pilot': 'intermediate_scale', 'scale_confirmation': 'scale_confirmation',
           'scale_expansion': 'scale_expansion'}


def commands(study, run):
    run = Path(run).resolve()
    protocol = run / 'protocol.json'
    record = json.loads(protocol.read_text())
    source = record['inputs']['source_run']
    data = record['inputs']['data_dir']
    scripts = ROOT / 'scripts' / SCRIPTS[study]
    base = ['--run', str(run), '--runtime', str(ROOT)]
    commands = [['audit.py', *base]]
    if study == 'scale_pilot':
        commands += [['frozen_sweep.py', '--source-run', source, '--runtime', str(ROOT),
                      '--data-dir', data, '--intermediate-run', str(run), '--protocol', str(protocol),
                      '--output', str(run / 'frozen_after_training')],
                     ['analyze.py', '--source-run', source, '--intermediate-run', str(run),
                      '--protocol', str(protocol), '--output', str(run / 'analysis')]]
    else:
        commands += [['frozen_sweep.py', *base, '--data-dir', data, '--protocol', str(protocol),
                      '--output', str(run / 'frozen_after_training')]]
        if study == 'scale_expansion':
            commands += [['regression_prediction_audit.py', *base,
                          '--output', str(run / 'regression_prediction_audit.json')]]
        args = ['--run', str(run)] if study == 'scale_expansion' else [
            '--source-run', source, '--intermediate-run', str(run),
            '--pilot-summary', record['inputs']['pilot_summary']]
        commands += [['analyze.py', *args, '--protocol', str(protocol),
                      '--sweep-rows', str(run / 'frozen_after_training/frozen_sweep_per_seed.json'),
                      '--sweep-summary', str(run / 'frozen_after_training/summary.json'),
                      '--output', str(run / 'analysis')]]
    return [[sys.executable, str(scripts / name), *args] for name, *args in commands]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=list(SCRIPTS), required=True)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2',
               VECLIB_MAXIMUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    for command in commands(args.study, args.run):
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    print('Audited and analyzed:', args.run / 'analysis')


if __name__ == '__main__':
    main()
