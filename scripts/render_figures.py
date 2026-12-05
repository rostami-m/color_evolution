#!/usr/bin/env python3
"""Render the focused size results and complete size sensitivity from saved observations."""
import argparse
import csv
import json
import os
from pathlib import Path
import tempfile
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'vr-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

MODES = ('classify', 'regress', 'shuffled', 'untrained')
LABELS = dict(classify='Classification', regress='Illuminant regression',
              shuffled='Shuffled labels', untrained='Initialization')
COLORS = dict(classify='#0072B2', regress='#D55E00', shuffled='#009E73', untrained='#777777')
STYLES = dict(classify='-', regress='--', shuffled='-.', untrained=':')


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=root/'source_data')
    parser.add_argument('--output', type=Path, default=root/'figures')
    parser.add_argument('--main-only', action='store_true', help='Render the focused figure from a main-scope rerun without requiring sensitivity cells.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records = list(csv.DictReader((args.source/'network_measurements.csv').open()))
    groups = list(csv.DictReader((args.source/'group_summary.csv').open()))
    index = {(r['condition'], r['mode'], r['metric']): r for r in groups}
    def stat(size, mode, metric, partition='S0', dilation=1):
        r = index[(f'{partition}_p{size}_d{dilation}', mode, metric)]
        return float(r['mean']) if r['mean'] else np.nan, int(r['n'])
    # Every exported mean and valid count must reproduce from per-network source data.
    failures = []
    for r in groups:
        values = [float(n[r['metric']]) for n in records
                  if n['condition'] == r['condition'] and n['mode'] == r['mode'] and n[r['metric']]]
        if len(values) != int(r['n']) or (values and not np.isclose(np.mean(values), float(r['mean']), atol=1e-12, rtol=1e-12)):
            failures.append((r['condition'], r['mode'], r['metric']))
    if failures:
        raise ValueError(f'Source-data summary mismatch: {failures[:10]}')
    plt.rcParams.update({'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
                         'legend.fontsize': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    sizes = [9, 15, 27]
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.5), constrained_layout=True)
    ax = axes[0, 0]
    for mode in MODES:
        ax.plot(sizes, [stat(s, mode, 'amplitude_opponent_count')[0] for s in sizes],
                marker='o', color=COLORS[mode], ls=STYLES[mode], label=LABELS[mode])
    all_counts = [stat(s, m, 'amplitude_opponent_count')[0] for s in sizes for m in MODES]
    ns = {stat(s, m, 'amplitude_opponent_count')[1] for s in sizes for m in MODES}
    ax.set(title='A  Amplitude-based weight count', ylabel='Mean number of filters (out of 8)', ylim=(-.12, max(4.1, max(all_counts)*1.18)))
    ax.text(.97, .93, f'{next(iter(ns))} seeds per condition' if len(ns)==1 else 'Valid counts in source table', transform=ax.transAxes, ha='right', fontsize=8)
    ax = axes[0, 1]
    for mode in MODES:
        ax.plot(sizes, [stat(s, mode, 'normalized_threshold_fraction')[0] for s in sizes],
                marker='o', color=COLORS[mode], ls=STYLES[mode])
    fractions = [stat(s, m, 'normalized_threshold_fraction')[0] for s in sizes for m in MODES]
    ax.set(title='B  Amplitude-normalized control', ylabel='Fraction exceeding null threshold', ylim=(-.003, max(.05, max(fractions)*1.18)))
    ax.text(.97, .93, f'{next(iter(ns))} seeds per condition' if len(ns)==1 else 'Valid counts in source table', transform=ax.transAxes, ha='right', fontsize=8)
    ax = axes[0, 2]
    for mode in ('classify', 'untrained'):
        for metric, ls, marker, label in [('common9_local_BY', '-', 'o', 'Common 9×9 probe'),
                ('reference_gray_native_local_BY', '--', 's', 'Training-size probe')]:
            values = [stat(s, mode, metric) for s in sizes]
            ax.plot(sizes, [v[0] for v in values], color=COLORS[mode], ls=ls, marker=marker,
                    label=f'{LABELS[mode]}: {label}')
    response_values = [stat(s, m, metric)[0] for s in sizes for m in ('classify','untrained')
                       for metric in ('common9_local_BY','reference_gray_native_local_BY')]
    finite_response = [v for v in response_values if np.isfinite(v)]
    ax.set(title='C  Training size and probe size', ylabel='Signed local BY response',
           ylim=(min([0]+[v*1.15 for v in finite_response]), max([.090]+[v*1.5 for v in finite_response])))
    counts_c = ', '.join(str(stat(s, 'classify', 'common9_local_BY')[1]) for s in sizes)
    counts_i = ', '.join(str(stat(s, 'untrained', 'common9_local_BY')[1]) for s in sizes)
    ax.text(.03, .03, f'Common-probe n: class. {counts_c}; init. {counts_i}', transform=ax.transAxes, fontsize=6.7)
    ax = axes[1, 0]
    fixed = list(csv.DictReader((args.source/'fixed_weights_probe_measurements.csv').open()))
    values = []
    for size in sizes:
        selected = [float(r['value']) for r in fixed if int(r['patch_size']) == size
                    and r['axis'] == 'BY' and r['scope'] == 'local_target'
                    and int(r['dilation']) == 1 and r['metric'] == 'normalized_shift' and r['value']]
        values.append(np.mean(selected))
    ax.plot([3, 5, 9], values, 'o-', color=COLORS['classify'], label='Test sampling spacing d = 1')
    matched = [float(r['value']) for r in fixed if int(r['patch_size']) == 27 and int(r['dilation']) == 3
               and r['axis'] == 'BY' and r['scope'] == 'local_target'
               and r['metric'] == 'normalized_shift' and r['value']]
    ax.plot(9, np.mean(matched), 'D', color='#CC79A7', label='Matched spacing d = 3')
    fixed_n = len([r for r in fixed if int(r['patch_size'])==9 and int(r['dilation'])==1 and r['axis']=='BY'
                   and r['scope']=='local_target' and r['metric']=='normalized_shift' and r['value']])
    bounds = [float(v) for v in [*values, np.mean(matched)] if np.isfinite(v)]
    ax.set(title='D  Fixed 9×9-trained weights', xlabel='Test target width (pixels)', ylabel='Signed local BY response',
           xticks=[3, 5, 9], ylim=(min([0]+[v*1.15 for v in bounds]), max([.036]+[v*1.35 for v in bounds])))
    ax.text(.03, .04, f'9×9 calibration n = {fixed_n}', transform=ax.transAxes, va='bottom', fontsize=8)
    ax.legend(loc='upper right', fontsize=7, frameon=False)
    for ax, metric, title, ylabel in [
        (axes[1, 1], 'amplitude_opponent_count', 'E  Training with matched support', 'Mean number of filters (out of 8)'),
        (axes[1, 2], 'common9_local_BY', 'F  Common probe after support matching', 'Signed local BY response')]:
        conditions = [(9, 1), (27, 1), (27, 3)]
        means = [stat(s, 'classify', metric, dilation=d)[0] for s, d in conditions]
        ns = [stat(s, 'classify', metric, dilation=d)[1] for s, d in conditions]
        ax.bar(range(3), means, color=['#75B6DA', '#0072B2', '#CC79A7'], width=.65)
        ax.set(title=title, ylabel=ylabel, xticks=range(3), xticklabels=['9×9\nd = 1', '27×27\nd = 1', '27×27\nd = 3'])
        ax.set_xlabel('Training geometry')
        for x, m, n in zip(range(3), means, ns):
            ax.annotate(f'n={n}', (x, m), xytext=(0, 4), textcoords='offset points', ha='center', fontsize=8)
        finite_means = [v for v in means if np.isfinite(v)]
        ax.set_ylim(min([0]+[v*1.25 for v in finite_means]), max([.001]+[v*1.25 for v in finite_means]))
    for ax in axes[0]:
        ax.set_xticks(sizes)
        ax.set_xlabel('Training pattern width (pixels)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=4, frameon=False)
    axes[0, 2].legend(loc='upper left', fontsize=6.5, frameon=False)
    for ext in ('pdf', 'png'):
        fig.savefig(args.output/f'focused_size_context.{ext}', dpi=180)
    plt.close(fig)
    # All five existing sizes remain visible; scene allocations are displayed separately.
    metrics = ['amplitude_opponent_count', 'continuous_D', 'normalized_threshold_fraction',
               'common9_local_BY', 'reference_gray_native_local_BY', 'accuracy']
    titles = ['Amplitude-based count', 'Continuous normalized score', 'Normalized threshold fraction',
              'Common 9×9 local BY response', 'Training-size local BY response', 'Classification accuracy']
    full_sizes = [9, 15, 21, 27, 45]
    if not args.main_only:
        fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.0), constrained_layout=True)
        for ax, metric, title in zip(axes.flat, metrics, titles):
            for part, color in zip(('S0', 'S1', 'S2', 'S3'), ('#0072B2', '#D55E00', '#009E73', '#CC79A7')):
                ax.plot(full_sizes, [stat(s, 'classify', metric, partition=part)[0] for s in full_sizes],
                        marker='o', label=part, color=color)
            ax.set(title=title, xlabel='Training pattern width (pixels)', xticks=full_sizes)
            if metric == 'amplitude_opponent_count': ax.set_ylabel('Mean count (out of 8)')
            if 'BY' in metric: ax.set_ylabel('Signed normalized response')
        n_set = {stat(s,'classify','amplitude_opponent_count',partition=p)[1] for s in full_sizes for p in ('S0','S1','S2','S3')}
        n_text = f'{next(iter(n_set))} seeds each' if len(n_set)==1 else 'seed counts in source table'
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside upper center', ncol=4, frameon=False,
                   title=f'Related scene partitions ({n_text}; finite calibration counts in source table)')
        for ext in ('pdf', 'png'):
            fig.savefig(args.output/f'complete_size_sensitivity.{ext}', dpi=180)
        plt.close(fig)
    # Companion table exposes calibration exclusions and avoids hidden pooling.
    fields = ['condition', 'partition', 'mode', 'patch_size', 'dilation', 'metric', 'mean', 'median', 'n', 'n_total', 'undefined_seeds']
    selected_rows = [r for r in groups if r['metric'] in metrics]
    with (args.output/'focused_and_sensitivity_table.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(selected_rows)
    (args.output/'validation.json').write_text(json.dumps(dict(status='passed',
        checked_group_means=len(groups), observations=len(records),
        all_group_counts_and_means_match=True,
        display='Available-case descriptive means; no error bars, new hypothesis tests, or pooled partitions.'), indent=2) + '\n')
    print(f'Rendered {1 if args.main_only else 2} figure(s) and source table; validated {len(groups)} group means.')


if __name__ == '__main__':
    main()
