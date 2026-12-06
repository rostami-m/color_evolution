#!/usr/bin/env python3
"""Render the mechanistic/control-cohort figure from freshly recomputed statistics.

First run reanalyze_mechanistic.py. This wrapper reuses plotting methods only;
it does not read any of the aggregate audit files.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', type=Path, required=True,
                        help='Directory written by reanalyze_mechanistic.py')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists():
        raise SystemExit('Choose a new output directory to protect retained figures.')
    source = args.analysis/'original_claims.json'
    results = json.loads(source.read_text())
    expected = hashlib.sha256((root/'source_data/original_model_records.jsonl.gz').read_bytes()).hexdigest()
    if expected != results['input_sha256']:
        raise ValueError('Reanalysis does not match this package raw-input export')
    spec = importlib.util.spec_from_file_location('induction_figure_layout', root/'code/scripts/plot_study.py')
    layout = importlib.util.module_from_spec(spec); spec.loader.exec_module(layout)
    # Bypass the full-study constructor, which loads unrelated aggregate files.
    fig = layout.StudyFigures.__new__(layout.StudyFigures)
    fig.out = args.output; fig.out.mkdir(parents=True)
    fig.records = []; fig.layout_checks = []
    fig.illusions = {'illusions': results['illusions']}
    fig.extra = {'mach_and_contour': results['mach_and_contour']}
    layout.plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 12.5,
        'axes.titlesize': 13, 'axes.labelsize': 12.5,
        'xtick.labelsize': 12.5, 'ytick.labelsize': 12.5,
        'legend.fontsize': 12.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
        'text.color': layout.INK, 'axes.labelcolor': layout.INK,
        'xtick.color': layout.INK, 'ytick.color': layout.INK,
        'axes.titleweight': 'bold', 'legend.framealpha': 1.,
        'legend.edgecolor': '#DDE3E7', 'figure.facecolor': 'white'})
    fig.induction()
    provenance = dict(raw_input_sha256=results['input_sha256'],
        analysis_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        records=fig.records, layout_checks=fig.layout_checks,
        description='All plotted summaries were recalculated from mechanistic/control per-model observations by reanalyze_mechanistic.py.')
    (args.output/'signed_induction_source_data.json').write_text(json.dumps(provenance, indent=2)+'\n')


if __name__ == '__main__':
    main()
