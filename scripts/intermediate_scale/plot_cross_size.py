#!/usr/bin/env python3
"""Plot complete cross-training/probe-size summaries without changing frozen results.

Usage: python plot_cross_size.py --sweep-summary SUMMARY --output-dir OUT
Requires the complete 120-network multi-size sweep; never fills missing results.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '2')
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'color_cross_size_mpl'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

TRAINING_SIZES = [9, 15, 21, 27, 45]
PROBE_SIZES = [9, 15, 21, 27, 45, 63, 81]
SUPPORT_SIZES = [9, 27, 45, 63, 81]
NEW_CONDITIONS = ['p15_fixed', 'p21_fixed', 'p45_fixed']
OLD_CONDITIONS = ['p9_baseline', 'p27_fixed', 'p27_dilated']


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unique(rows, description, **criteria):
    selected = [r for r in rows if all(r.get(key) == value for key, value in criteria.items())]
    if len(selected) != 1:
        raise ValueError(f'{description}: expected one complete summary row, found {len(selected)}.')
    return selected[0]


def estimate(block, n_planned, n_valid):
    if block.get('n_planned') != n_planned or block.get('n_valid') != n_valid:
        raise ValueError('Mean/interval does not use its declared matched cohort.')
    if not n_valid:
        if block.get('mean') is not None:
            raise ValueError('Zero-valid summary cannot contain a numerical mean.')
        return np.nan, np.full(2, np.nan)
    value = float(block['mean'])
    interval = np.asarray(block['ci95'], dtype=float)
    if not np.isfinite(value) or interval.shape != (2,) or not np.isfinite(interval).all():
        raise ValueError('Missing or nonfinite mean/confidence interval; do not substitute zero.')
    if interval[0] > interval[1]:
        raise ValueError('Invalid confidence interval ordering.')
    return value, interval


def select_plot_data(summary):
    """Require matched cohorts rather than comparing original N=30 to pilot N=10."""
    if summary.get('study') != 'multi_size_center_surround_pilot' or summary.get('schema_version') != 2:
        raise ValueError('Expected schema-version2 multi-size pilot sweep.')
    if not summary.get('reference_compatibility', {}).get('passed'):
        raise ValueError('Published probe compatibility must pass before plotting.')
    if summary.get('n_source_networks') != 120 or summary.get('n_sweep_rows') != 2640:
        raise ValueError('Complete 90 original + 30 new classifiers are required; no incomplete plots.')
    for condition in OLD_CONDITIONS + NEW_CONDITIONS:
        expected = list(range(30 if condition in OLD_CONDITIONS else 10))
        if summary.get('condition_planned_seeds', {}).get(condition) != expected:
            raise ValueError(f'Unexpected or partial planned seed cohort: {condition}.')

    matrix = np.empty((len(TRAINING_SIZES), len(PROBE_SIZES)))
    matrix_ci = np.empty((*matrix.shape, 2))
    common_valid = None
    training_curves = summary.get('joint_valid_training_size_trends', [])
    for column, probe_size in enumerate(PROBE_SIZES):
        curve = unique(training_curves, f'Common-probe training curve at{probe_size}',
                       probe_patch_size=probe_size, probe_dilation=1, axis='BY',
                       scope='local_target', metric='normalized_shift')
        if curve.get('training_patch_sizes') != TRAINING_SIZES or curve.get('planned_seeds') != list(range(10)):
            raise ValueError('Cross-training panels require all five sizes and matched planned seeds0–9.')
        valid = curve['valid_seeds']
        if len(set(valid)) != len(valid) or any(seed not in range(10) for seed in valid):
            raise ValueError('Invalid common seed identities.')
        if common_valid is None:
            common_valid = valid
        elif valid != common_valid:
            raise ValueError('Valid seed identities differ across probe columns; recompute a common cohort before plotting.')
        if curve['n_joint_valid'] != len(valid):
            raise ValueError('Common-valid count disagrees with seed identities.')
        for row, training_size in enumerate(TRAINING_SIZES):
            matrix[row, column], matrix_ci[row, column] = estimate(curve['means'][str(training_size)], 10, len(valid))

    old_curve = unique(summary['joint_valid_size_trends'], 'Original 9-trained fixed-support curve',
                       source_condition='p9_baseline', axis='BY', scope='local_target', metric='normalized_shift')
    if old_curve['probe_sizes'] != PROBE_SIZES or old_curve['planned_seeds'] != list(range(30)):
        raise ValueError('Panel C requires the complete original 30-seed planned cohort.')
    old_valid = old_curve['valid_seeds']
    if old_curve['n_joint_valid'] != len(old_valid):
        raise ValueError('Original common-valid seed count is inconsistent.')
    fixed, fixed_ci = [], []
    for probe_size in PROBE_SIZES:
        value, ci = estimate(old_curve['means'][str(probe_size)], 30, len(old_valid))
        fixed.append(value)
        fixed_ci.append(ci)
    support, support_ci = [fixed[0]], [fixed_ci[0]]
    for probe_size in SUPPORT_SIZES[1:]:
        dilation = probe_size // 9
        recovery = unique(summary['paired_recovery_contrasts'], f'Matched-support cohort at{probe_size}',
                          source_condition='p9_baseline', axis='BY', scope='local_target', metric='normalized_shift',
                          comparison=f'matched{probe_size}d{dilation}_minus9d1')
        if recovery['planned_seeds'] != list(range(30)) or recovery['valid_seeds'] != old_valid:
            raise ValueError('Panel C support-matched controls have different valid seeds; require a common cohort.')
        mean_row = unique(summary['frozen_sweep'], f'Matched-support estimate at{probe_size}',
                          source_condition='p9_baseline', patch_size=probe_size, dilation=dilation, axis='BY')
        value, ci = estimate(mean_row['metrics']['local_target']['normalized_shift'], 30, len(old_valid))
        support.append(value)
        support_ci.append(ci)
    return dict(matrix=matrix, matrix_ci=matrix_ci, pilot_valid_seeds=common_valid,
                fixed=np.asarray(fixed), fixed_ci=np.asarray(fixed_ci),
                support=np.asarray(support), support_ci=np.asarray(support_ci),
                original_valid_seeds=old_valid)


def draw_intervals(ax, x, mean, interval, color, marker, label=None):
    # Draw endpoints directly: a percentile interval need not enclose its estimate.
    ax.vlines(x, interval[:, 0], interval[:, 1], color=color, linewidth=1.5, alpha=.8)
    cap = .65
    ax.hlines(interval[:, 0], np.asarray(x) - cap, np.asarray(x) + cap, color=color, linewidth=1.2)
    ax.hlines(interval[:, 1], np.asarray(x) - cap, np.asarray(x) + cap, color=color, linewidth=1.2)
    ax.plot(x, mean, color=color, marker=marker, markersize=5.5, linewidth=1.6, label=label)


def caption_record(summary_path, summary, data):
    n = len(data['pilot_valid_seeds'])
    old_n = len(data['original_valid_seeds'])
    caption = (
        'Training size and probe size distinguish learned contextual response strength from its expression. '
        f'(A) Each heatmap cell is the mean calibrated local BY shift for a training-size/probe-size pair, '
        f'using the same {n} valid seed blocks from the ten planned pilot seeds across all five training sizes '
        'and seven fixed-support probe sizes. Each cell shows its mean and valid n. '
        '(B) The first heatmap column is expanded: the same 9-pixel probe tests every training condition, '
        'with 95% seed-bootstrap intervals from the matched analysis. '
        f'(C) The separate original 9-trained cohort uses {old_n} common-valid seeds from 30 planned seeds. '
        'Its learned weights are fixed while probe width changes. Fixed dilation1 is compared with '
        'proportional dilation at widths9/27/45/63/81 (dilation1/3/5/7/9). '
        'Positive local shifts indicate assimilation; negative shifts indicate contrast. '
        'Target width is one third of pattern width. Axes refer to model pixels, not visual angle. '
        'Lines join tested conditions and do not constitute fitted response curves.'
    )
    return dict(title='Color induction across training and probe sizes', caption=caption,
                source_summary=str(summary_path.resolve()), source_summary_sha256=sha256(summary_path),
                plot_script_sha256=sha256(__file__), source_protocol_sha256=summary.get('protocol_sha256'),
                source_analysis_script_sha256=summary.get('script_sha256'),
                synthetic_test_fixture=bool(summary.get('synthetic_fixture', False)),
                panels=dict(A=dict(training_sizes=TRAINING_SIZES, probe_sizes=PROBE_SIZES, dilation=1,
                                   n_planned=10, common_valid_seeds=data['pilot_valid_seeds'],
                                   means=data['matrix'].tolist()),
                            B=dict(probe_size=9, dilation=1, training_sizes=TRAINING_SIZES,
                                   n_planned=10, common_valid_seeds=data['pilot_valid_seeds'],
                                   means=data['matrix'][:, 0].tolist(), ci95=data['matrix_ci'][:, 0].tolist()),
                            C=dict(training_size=9, n_planned=30, common_valid_seeds=data['original_valid_seeds'],
                                   fixed_support_probe_sizes=PROBE_SIZES, fixed_support_dilation=1,
                                   fixed_means=data['fixed'].tolist(), fixed_ci95=data['fixed_ci'].tolist(),
                                   proportional_support_probe_sizes=SUPPORT_SIZES,
                                   proportional_support_dilations=[p // 9 for p in SUPPORT_SIZES],
                                   proportional_means=data['support'].tolist(), proportional_ci95=data['support_ci'].tolist())),
                limitations=['Ten planned seeds per new training size form an exploratory pilot.',
                             'Intervals resample network/data seeds within one fixed scene partition, not independent datasets.',
                             'Undefined calibrations remain undefined; they are excluded by explicitly common-valid seed masks.',
                             'Panels A/B and C use different explicitly labeled cohorts; do not treat their means as paired across panels.',
                             'Support-matched responses are a frozen-weight geometry control, not independent biological validation.',
                             'Boundary access and model pixels do not supply a calibrated cortical receptive-field or visual-angle mapping.',
                             'Calibrated local feature shifts are model measurements, not validated human appearance estimates.'])


def render(summary_path, output_dir):
    summary_path, output_dir = Path(summary_path), Path(output_dir)
    summary = json.loads(summary_path.read_text())
    data = select_plot_data(summary)  # Validate everything before producing any artifact.
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {suffix: output_dir / f'cross_size_separation.{suffix}' for suffix in ('png', 'pdf', 'caption.json')}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError('Figure artifacts already exist; use a new output directory.')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelsize': 10,
                         'axes.titlesize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig = plt.figure(figsize=(17.8, 6.4))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.55, 1., 1.35], left=.055, right=.985,
                           bottom=.22, top=.78, wspace=.36)
    heat, learn, acute = [fig.add_subplot(grid[0, i]) for i in range(3)]
    n = len(data['pilot_valid_seeds'])
    old_n = len(data['original_valid_seeds'])
    finite_matrix = data['matrix'][np.isfinite(data['matrix'])]
    limit = max(float(np.abs(finite_matrix).max()), 1e-8) if len(finite_matrix) else 1.
    cmap = plt.get_cmap('RdBu_r').copy()
    cmap.set_bad('#e3e6e8')
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    image = heat.imshow(np.ma.masked_invalid(data['matrix']), cmap=cmap, norm=norm, aspect='auto', interpolation='nearest')
    for row, column in np.ndindex(data['matrix'].shape):
        value = data['matrix'][row, column]
        if not np.isfinite(value):
            heat.text(column, row, 'undefined\nn=0', ha='center', va='center', fontsize=8, color='#40505e')
            continue
        rgb = cmap(norm(value))[:3]
        luminance = np.dot(rgb, [.2126, .7152, .0722])
        heat.text(column, row, f'{value:.3f}\nn={n}', ha='center', va='center', fontsize=8.5,
                  color='white' if luminance < .48 else '#18222a')
    heat.set_xticks(range(len(PROBE_SIZES)), labels=PROBE_SIZES)
    heat.set_yticks(range(len(TRAINING_SIZES)), labels=TRAINING_SIZES)
    heat.set_xlabel('Probe width (pixels; dilation 1)')
    heat.set_ylabel('Training width (pixels; dilation 1)')
    heat.set_title(f'A  Training × probe geometry\nMatched pilot cohort: N=10, valid n={n}', loc='left', pad=13)
    bar = fig.colorbar(image, ax=heat, orientation='horizontal', fraction=.055, pad=.22, aspect=35)
    bar.set_label('Calibrated local BY shift (− contrast; + assimilation)', fontsize=9)
    if not len(finite_matrix):
        bar.ax.set_visible(False)

    draw_intervals(learn, TRAINING_SIZES, data['matrix'][:, 0], data['matrix_ci'][:, 0], '#286a90', 'o')
    learn.axhline(0, color='#7d858c', linewidth=.8, linestyle=':')
    learn.set_xticks(TRAINING_SIZES)
    learn.set_xlim(6, 48)
    learn.set_xlabel('Training width (pixels; dilation 1)')
    learn.set_ylabel('Calibrated local BY shift')
    learn.set_title(f'B  Learning at a common probe\n9-pixel probe; same N=10, valid n={n}', loc='left', pad=13)

    draw_intervals(acute, PROBE_SIZES, data['fixed'], data['fixed_ci'], '#286a90', 'o', 'Fixed local support (d=1)')
    draw_intervals(acute, SUPPORT_SIZES, data['support'], data['support_ci'], '#b65b21', 'D', 'Proportional sampling support')
    for p, value, upper in zip(SUPPORT_SIZES[1:], data['support'][1:], data['support_ci'][1:, 1]):
        acute.annotate(f'd={p // 9}', (p, upper), xytext=(0, 7), textcoords='offset points',
                       ha='center', color='#954715', fontsize=8)
    acute.axhline(0, color='#7d858c', linewidth=.8, linestyle=':')
    acute.set_xticks(PROBE_SIZES)
    acute.set_xlim(5, 85)
    acute.set_xlabel('Probe width (pixels; weights fixed)')
    acute.set_ylabel('Calibrated local BY shift')
    acute.set_title(f'C  Geometry without relearning\nOriginal 9-trained cohort: N=30, valid n={old_n}', loc='left', pad=13)
    acute.legend(loc='lower left', fontsize=8, frameon=False)
    for ax, intervals in [(learn, data['matrix_ci'][:, 0]),
                           (acute, np.concatenate([data['fixed_ci'], data['support_ci']]))]:
        intervals = intervals[np.isfinite(intervals).all(axis=1)]
        if not len(intervals):
            ax.set_ylim(-.5, .5)
            ax.set_yticks([])
            ax.text(.5, .5, 'No common valid calibrations\n(n=0)', transform=ax.transAxes,
                    ha='center', va='center', color='#40505e')
            continue
        lo = min(0., float(intervals[:, 0].min()))
        hi = max(0., float(intervals[:, 1].max()))
        span = max(hi - lo, 1e-5)
        ax.set_ylim(lo - .06 * span, hi + .22 * span)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e6e9eb', linewidth=.7)
        ax.set_axisbelow(True)
    title = 'Color induction across training and probe sizes'
    if summary.get('synthetic_fixture'):
        title = 'SYNTHETIC TEST FIXTURE — NO EXPERIMENTAL RESULTS'
    fig.suptitle(title, fontsize=17, fontweight='bold', y=.965)
    fig.text(.055, .90, 'Changing training geometry tests what is learned; changing probe geometry tests how the same weights express it.',
             fontsize=11, color='#40505e')
    fig.text(.055, .05, 'Target width = pattern width / 3. Model pixels, not visual angle. Bars: 95% seed-bootstrap intervals within one fixed scene partition.',
             fontsize=10, color='#40505e')
    fig.savefig(paths['png'], dpi=200)
    fig.savefig(paths['pdf'])
    plt.close(fig)
    record = caption_record(summary_path, summary, data)
    record['figure_sha256'] = {suffix: sha256(paths[suffix]) for suffix in ('png', 'pdf')}
    def clean(value):
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    paths['caption.json'].write_text(json.dumps(clean(record), indent=2, allow_nan=False) + '\n')
    return {key: str(value) for key, value in paths.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep-summary', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(render(args.sweep_summary, args.output_dir), indent=2))


if __name__ == '__main__':
    main()
