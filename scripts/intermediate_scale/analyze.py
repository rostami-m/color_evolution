#!/usr/bin/env python3
"""Compare complete, protocol-specified E1 cohorts without changing source results.

The extension is prospectively specified after the endpoint observations. It is
not a replacement for the published primary analysis. No calibration, training,
metric selection, or fitted response curve is performed by this script.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'color_intermediate_mpl'))

import numpy as np

MODES = ('untrained', 'classify', 'regress', 'shuffled')
LABELS = {'untrained': 'Initialization', 'classify': 'Classifier',
          'regress': 'Regressor', 'shuffled': 'Shuffled labels'}
METRICS = {
    'chromatic_amplitude': ('Chromatic amplitude', 'Mean per-filter historical chromatic magnitude; amplitude dependent.'),
    'normalized_chromatic_energy': ('Normalized chromatic energy', 'Mean per-filter chromatic energy / total filter energy.'),
    'normalized_threshold_fraction': ('Normalized above-null fraction', 'Fraction of filters with normalized spatial score above matched initialization threshold.'),
    'continuous_D': ('Continuous normalized score D', 'Mean per-filter normalized chromatic energy × axis coherence × spatial sign balance.'),
    'amplitude_opponent_count': ('Amplitude-based opponent count', 'Historical amplitude-dependent above-threshold fraction × number of filters; not a physiological cell count.'),
    'accuracy': ('Held-out classification accuracy', 'Native trained-head test accuracy; not applicable to regressor.'),
    'r2': ('Held-out illuminant R²', 'Native trained-head test R²; applicable only to regressor.'),
    'local_BY': ('Local BY induction', 'Polarity-odd local target shift: (positive-surround response minus negative-surround response)/2; original calibration retained.'),
    'local_RG': ('Local RG induction', 'Polarity-odd local target shift with unchanged RG calibration.'),
    'global_BY': ('Global BY representation shift', 'Polarity-odd pooled readout shift with original target calibration; not local filling-in.'),
    'global_RG': ('Global RG representation shift', 'Polarity-odd pooled readout shift with original target calibration; not local filling-in.'),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path, hashes):
    path = Path(path).resolve()
    raw = path.read_bytes()
    hashes[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def finite(value):
    return value is not None and math.isfinite(float(value))


def comparison_plan(design):
    """Resolve declared sizes/seeds without making outcome-dependent choices."""
    training = design['training']
    analysis = design.get('analysis', {})
    sweep = design.get('frozen_sweep', {})
    new_sizes = training.get('patch_sizes', [training.get('patch_size')])
    sizes = analysis.get('training_patch_sizes', [9, 15, 27])
    existing = {int(k): v for k, v in analysis.get('existing_conditions',
                                                  {'9': 'p9_baseline', '27': 'p27_fixed'}).items()}
    new = {int(k): v for k, v in analysis.get('new_conditions',
                                             {'15': 'p15_fixed'}).items()}
    seeds = training['seeds']
    if not seeds or seeds != list(range(len(seeds))):
        raise ValueError('Protocol must declare matched consecutive seeds starting at zero')
    if sizes != sorted(set(sizes)) or set(sizes) != set(existing) | set(new):
        raise ValueError('Declared training sizes and condition mappings disagree')
    if set(existing) & set(new) or set(new_sizes) != set(new):
        raise ValueError('New training sizes and condition mappings disagree')
    if training['models'] != list(MODES) or training['dilation'] != 1:
        raise ValueError('Expected all four frozen model modes with dilation one')
    if existing != {9: 'p9_baseline', 27: 'p27_fixed'}:
        raise ValueError('Original endpoint conditions must remain unchanged')
    boundaries = {}
    for size in sizes:
        target = size // 3
        if size % 3 or size % 2 == 0 or target < 3 or target % 2 == 0:
            raise ValueError('Require odd centered patterns and one-third-width odd targets')
        declared_target = training.get('target_sizes', {}).get(str(size), target)
        if size in new and declared_target != target:
            raise ValueError('Declared target width differs from one third of the patch')
        boundaries[size] = (target * target - (target - 2)**2) / (target * target)
    declared_boundaries = design.get('selection', {}).get('boundary_fractions', {})
    for size, fraction in declared_boundaries.items():
        if int(size) in boundaries and not math.isclose(fraction, boundaries[int(size)], abs_tol=1e-12):
            raise ValueError('Protocol boundary fraction differs from fixed-kernel geometry')
    draws = analysis.get('bootstrap_draws', sweep.get('bootstrap_draws', 10000))
    if draws != 10000:
        raise ValueError('Expected 10,000 prespecified bootstrap draws')
    return dict(sizes=sizes, seeds=seeds, existing=existing, new=new,
                conditions={**existing, **new}, boundary_fractions=boundaries,
                bootstrap_draws=draws,
                bootstrap_seed=analysis.get('bootstrap_seed', sweep.get('bootstrap_seed', 20261202)))


def summarize(values, seeds, draws=10000, bootstrap_seed=20261202):
    """Seed bootstrap with explicit missing-value accounting and no zero fill."""
    valid = [s for s in seeds if finite(values[s])]
    missing = [s for s in seeds if s not in valid]
    vector = np.asarray([values[s] for s in valid], dtype=float)
    out = dict(mean=None, ci95=None, n=len(valid), n_total=len(seeds),
               valid_seeds=valid, undefined_seeds=missing,
               values_by_seed={str(s): float(values[s]) if finite(values[s]) else None for s in seeds})
    if len(vector):
        out['mean'] = float(vector.mean())
    if len(vector) > 1:
        rng = np.random.default_rng(bootstrap_seed)
        boot = vector[rng.integers(len(vector), size=(draws, len(vector)))].mean(axis=1)
        out['ci95'] = np.quantile(boot, [.025, .975]).tolist()
    return out


def exact_sign_test(values):
    """Two-sided exact binomial sign test; exact zeros are ties, not failures."""
    values = [float(v) for v in values if finite(v)]
    positive = sum(v > 0 for v in values)
    negative = sum(v < 0 for v in values)
    n = positive + negative
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n) if n else 1.
    return dict(two_sided_p=p if values else None, n_nonzero=n,
                n_positive=positive, n_negative=negative, n_ties=len(values) - n)


def holm_adjacent(contrasts):
    """Adjust every declared adjacent contrast; missing tests retain their slot."""
    family_size = len(contrasts)
    order = sorted(range(family_size), key=lambda i: contrasts[i]['sign_test']['two_sided_p']
                   if contrasts[i]['sign_test']['two_sided_p'] is not None else 1.)
    maximum = 0.
    for rank, i in enumerate(order):
        p = contrasts[i]['sign_test']['two_sided_p']
        maximum = max(maximum, (family_size - rank) * (p if p is not None else 1.))
        contrasts[i]['sign_test']['holm_p_within_adjacent_contrasts'] = min(1., maximum) if p is not None else None
        contrasts[i]['sign_test']['holm_family_size'] = family_size


def mean_order(means):
    if any(v is None for v in means):
        return 'undefined'
    changes = np.diff(means)
    if np.all(changes == 0):
        return 'flat'
    if np.all(changes >= 0):
        return 'nondecreasing'
    if np.all(changes <= 0):
        return 'nonincreasing'
    return 'nonmonotonic'


def make_curve(values, seeds, boundary_fractions, draws, bootstrap_seed, sizes=None):
    sizes = list(sizes) if sizes is not None else sorted(values)
    summaries = {str(size): summarize(values[size], seeds, draws, bootstrap_seed) for size in sizes}
    common = [s for s in seeds if all(finite(values[size][s]) for size in sizes)]
    common_summaries = {str(size): summarize({s: values[size][s] if s in common else None for s in seeds},
                                            seeds, draws, bootstrap_seed) for size in sizes}
    contrasts = []
    for first, second in zip(sizes[:-1], sizes[1:]):
        difference = {s: float(values[second][s] - values[first][s])
                      if finite(values[first][s]) and finite(values[second][s]) else None for s in seeds}
        result = summarize(difference, seeds, draws, bootstrap_seed)
        contrasts.append(dict(contrast=f'{second}-{first}', summary=result,
                              sign_test=exact_sign_test(difference.values())))
    holm_adjacent(contrasts)
    interpolation = {}
    for size in sizes:
        if not 9 < size < 27:
            continue
        alpha = (boundary_fractions[size] - boundary_fractions[9]) / (boundary_fractions[27] - boundary_fractions[9])
        common_three = [s for s in seeds if all(finite(values[p][s]) for p in (9, size, 27))]
        residual = {s: float(values[size][s] - ((1 - alpha) * values[9][s] + alpha * values[27][s]))
                    if s in common_three else None for s in seeds}
        interpolation[str(size)] = dict(
            formula=f'value{size} - ((1-alpha)*value9 + alpha*value27)', alpha=alpha,
            summary=summarize(residual, seeds, draws, bootstrap_seed),
            interpretation='Descriptive deviation from the original endpoint chord in boundary-fraction coordinates; not a fitted mechanistic prediction or additional hypothesis test.')
    return dict(sizes=sizes, per_size=summaries, adjacent_contrasts=contrasts,
                common_valid_all_sizes=dict(seeds=common, n=len(common), per_size=common_summaries,
                    observed_mean_order=mean_order([common_summaries[str(size)]['mean'] for size in sizes])),
                observed_available_case_mean_order=mean_order([summaries[str(size)]['mean'] for size in sizes]),
                boundary_fraction_interpolation=interpolation,
                interpolation_note='Only sizes strictly within the original 9-to-27 endpoint range are interpolated. No extrapolation to larger sizes is made.')


def odd_shift(row, axis, field, amplitude):
    records = row['illusions']['axes'][axis]['simultaneous']
    if len(records) != 2:
        raise ValueError('Expected exactly two polarity probes')
    plus = [r for r in records if math.isclose(r['surround_contrast'], amplitude, abs_tol=1e-12)]
    minus = [r for r in records if math.isclose(r['surround_contrast'], -amplitude, abs_tol=1e-12)]
    if len(plus) != 1 or len(minus) != 1:
        raise ValueError('Unexpected stimulus contrast or duplicate polarity')
    a, b = plus[0][field], minus[0][field]
    return (float(a) - float(b)) / 2 if finite(a) and finite(b) else None


def extract(row, amplitude):
    m = row['metrics']
    numbers = dict(chromatic_amplitude=float(np.mean(m['legacy']['chromatic_power'])),
                   normalized_chromatic_energy=m['normalized_chromatic_power'],
                   normalized_threshold_fraction=m['double_opponent_fraction'],
                   continuous_D=m['double_opponency_score'],
                   amplitude_opponent_count=m['legacy']['double_opponent_fraction'] * m['n_filters'],
                   accuracy=row['performance']['test'].get('accuracy'),
                   r2=row['performance']['test'].get('r2'))
    for key in ('chromatic_amplitude', 'normalized_chromatic_energy', 'normalized_threshold_fraction',
                'continuous_D', 'amplitude_opponent_count'):
        if not finite(numbers[key]):
            raise ValueError(f'Nonfinite required weight metric: {key}')
    performance_key = 'r2' if row['mode'] == 'regress' else 'accuracy'
    if not finite(numbers[performance_key]):
        raise ValueError(f'Missing required native performance: {performance_key}')
    if m['n_filters'] != 8:
        raise ValueError('Filter count differs from the frozen architecture')
    for axis in ('BY', 'RG'):
        numbers['local_' + axis] = odd_shift(row, axis, 'local_target_shift', amplitude)
        numbers['global_' + axis] = odd_shift(row, axis, 'readout_shift', amplitude)
    return numbers


def load_complete(source, intermediate, plan, hashes):
    """Validate completeness before producing any scientific summary artifact."""
    seeds, sizes, conditions = plan['seeds'], plan['sizes'], plan['conditions']
    expected_training = dict(dilation=1, noise='iid', n_train=4000, n_validation=800,
                             n_test=1000, epochs=80, batch_size=128, probes=True,
                             decode=True, training_device='mps', stage='E1')
    missing, configurations = [], {}
    for size in sizes:
        is_new = size in plan['new']
        root = intermediate if is_new else source
        condition = conditions[size]
        found = {}
        for path in sorted((root / 'configs').glob('*.json')):
            config = json.loads(path.read_text())
            if config.get('stage') != 'E1' or config.get('condition') != condition:
                continue
            seed = config['seed']
            if seed in found:
                raise ValueError(f'Duplicate {condition} seed {seed} configurations')
            if seed not in seeds:
                if is_new:
                    raise ValueError(f'Unexpected seed {seed} for new condition {condition}')
                continue
            found[seed] = path
        for seed in seeds:
            if seed not in found:
                missing.append(str(root / 'configs' / f'E1_{condition}_s{seed:02d}.json'))
                continue
            path = found[seed]
            config = read_json(path, hashes)
            expected = dict(expected_training, seed=seed, patch_size=size, condition=condition,
                            id=f'E1_{condition}_s{seed:02d}')
            if any(config.get(k) != v for k, v in expected.items()):
                raise ValueError(f'Configuration disagrees with frozen comparison: {path}')
            if config.get('models', list(MODES)) != list(MODES):
                raise ValueError(f'Model modes differ: {path}')
            configurations[(size, seed)] = config
            for mode in MODES:
                result = root / 'jobs' / config['id'] / f'{mode}.json'
                if not result.is_file():
                    missing.append(str(result))
    if missing:
        raise ValueError(f'Incomplete cohorts: {len(missing)} required files missing; no scientific summary written.\n'
                         + '\n'.join(missing[:20]))
    values, metadata = {}, []
    for size in sizes:
        root = intermediate if size in plan['new'] else source
        for seed in seeds:
            config = configurations[(size, seed)]
            if size != 27:
                reference = {k: v for k, v in configurations[(27, seed)].items()
                             if k not in ('id', 'condition', 'patch_size', 'models')}
                actual = {k: v for k, v in config.items() if k not in ('id', 'condition', 'patch_size', 'models')}
                if reference != actual:
                    raise ValueError(f'Unplanned configuration difference at size {size}, seed {seed}')
            for mode in MODES:
                path = root / 'jobs' / config['id'] / f'{mode}.json'
                row = read_json(path, hashes)
                expected_device = 'cpu_initialization' if mode == 'untrained' else 'mps'
                if row['seed'] != seed or row['mode'] != mode or row['config'] != config:
                    raise ValueError(f'Result identity/config mismatch: {path}')
                if row.get('training_device') != expected_device or row.get('precision') != 'float32':
                    raise ValueError(f'Mixed training backend/precision: {path}')
                if row.get('analysis_device') != 'cpu':
                    raise ValueError(f'Unexpected probe analysis backend: {path}')
                if mode != 'untrained' and (len(row['learning_curve']) != 80 or row['learning_curve'][-1]['epoch'] != 80):
                    raise ValueError(f'Incomplete training record: {path}')
                if not math.isclose(row['illusions']['contrast_amplitude'], .15, abs_tol=1e-12):
                    raise ValueError(f'Probe contrast changed: {path}')
                geometry = row['illusions']['geometry']
                if geometry['patch_size'] != size or geometry['target_size'] != size // 3 or row['illusions']['receptive_field_radius'] != 1:
                    raise ValueError(f'Probe geometry differs: {path}')
                numbers = extract(row, .15)
                values[(size, seed, mode)] = numbers
                metadata.append(dict(size=size, condition=conditions[size], seed=seed, mode=mode,
                                     path=str(path), sha256=hashes[str(path.resolve())],
                                     training_device=row['training_device'], analysis_device=row['analysis_device'],
                                     validation_gate=row.get('validation_gate'),
                                     calibration_norms={axis: {k: v for k, v in row['illusions']['axes'][axis].items()
                                                               if k.startswith('calibration_')} for axis in ('BY', 'RG')},
                                     metrics=numbers))
    return values, metadata


def preserve_original_primary(source, hashes):
    """Keep and verify all 30 original seed differences, independently of pilot n."""
    original = read_json(source / 'analysis' / 'E1.json', hashes)
    matches = [c for c in original['objective_comparisons'] if c['condition'] == 'PRIMARY_scale_by_objective']
    if len(matches) != 1:
        raise ValueError('Original frozen primary comparison is missing or duplicated')
    primary = matches[0]
    original_seeds = primary['paired_seeds']
    if original_seeds != list(range(30)):
        raise ValueError('The retained original primary must contain the original 30 seeds')
    expected_difference = []
    for seed in original_seeds:
        gaps = {}
        for size, condition in ((9, 'p9_baseline'), (27, 'p27_fixed')):
            fractions = {}
            for mode in ('classify', 'regress'):
                row = read_json(source / 'jobs' / f'E1_{condition}_s{seed:02d}' / f'{mode}.json', hashes)
                if row['seed'] != seed or row['mode'] != mode or row['config']['condition'] != condition:
                    raise ValueError('Original primary source identity differs')
                fractions[mode] = row['metrics']['double_opponent_fraction']
                if not finite(fractions[mode]):
                    raise ValueError('Undefined original primary metric')
            gaps[size] = fractions['classify'] - fractions['regress']
        expected_difference.append(gaps[27] - gaps[9])
    if not np.allclose(expected_difference, primary['differences'], rtol=0, atol=1e-12):
        raise ValueError('Current endpoint rows disagree with the preserved primary comparison')
    return primary


def draw_figures(artifact, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.size': 11, 'axes.titlesize': 11.5, 'axes.labelsize': 11,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    colors = dict(zip(MODES, ['#777777', '#167b9b', '#bc581e', '#9656a3']))
    sizes = artifact['sizes']

    def draw(ax, curves, title):
        for key, mode in curves:
            curve = artifact['curves'][key]
            summaries = [curve['per_size'][str(s)] for s in sizes]
            means = np.array([r['mean'] if r['mean'] is not None else np.nan for r in summaries])
            ci = np.array([r['ci95'] if r['ci95'] is not None else [np.nan, np.nan] for r in summaries])
            if not np.isfinite(means).any():
                continue
            color = colors.get(mode, '#333333')
            ax.plot(sizes, means, 'o-', color=color, label=LABELS.get(mode, mode), markersize=4)
            ax.vlines(sizes, ci[:, 0], ci[:, 1], color=color, linewidth=1.2)
        ax.set(title=title, xlabel='Patch width (pixels)', xticks=sizes)
        ax.spines[['top', 'right']].set_visible(False)
        ax.axhline(0, color='#bbbbbb', linewidth=.6, zorder=0)

    figure, axes = plt.subplots(2, 3, figsize=(12, 8.5))
    focal = [('classify/local_BY', 'classify', 'A  Classifier local BY induction'),
             ('objective_gap/normalized_threshold_fraction', 'gap', 'B  Normalized fraction: classifier − regressor'),
             ('classify/amplitude_opponent_count', 'classify', 'C  Classifier amplitude-based count'),
             ('classify/continuous_D', 'classify', 'D  Classifier normalized score D'),
             ('classify/accuracy', 'classify', 'E  Classifier held-out accuracy'),
             ('regress/r2', 'regress', 'F  Regressor held-out R²')]
    for ax, (key, mode, title) in zip(axes.flat, focal):
        draw(ax, [(key, mode)], title)
        ns = [artifact['curves'][key]['per_size'][str(s)]['n'] for s in sizes]
        ax.text(.04, .95, 'Valid n: ' + ' / '.join(map(str, ns)), transform=ax.transAxes, va='top', fontsize=9)
    figure.suptitle('Multi-size exploratory study: native probes and trained-head performance', y=.99)
    figure.text(.5, .015, 'Means and descriptive 95% seed-bootstrap intervals; lines join observed means, not a fitted curve.\n'
                'All training seeds retained; undefined calibrations excluded with denominators shown. Fixed scene partition.',
                ha='center', fontsize=9)
    figure.tight_layout(rect=(0, .065, 1, .97))
    figure.savefig(output / 'native_focal_curves.pdf')
    figure.savefig(output / 'native_focal_curves.png', dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(4, 3, figsize=(13, 15))
    for ax, (metric, (title, _)) in zip(axes.flat, METRICS.items()):
        draw(ax, [(f'{mode}/{metric}', mode) for mode in MODES if f'{mode}/{metric}' in artifact['curves']], title)
    axes.flat[-1].axis('off')
    legend = [Line2D([0], [0], color=colors[m], marker='o', label=LABELS[m]) for m in MODES]
    axes.flat[-1].legend(handles=legend, loc='center', frameon=False)
    axes.flat[-1].text(.5, .15, 'BY/RG > 0: assimilation\nGlobal shifts do not establish filling-in.\nPer-size and paired valid n in summary.json.',
                       transform=axes.flat[-1].transAxes, ha='center', fontsize=9)
    figure.suptitle('All specified native-size measurements and model modes', y=.995)
    figure.text(.5, .01, '95% seed-bootstrap intervals; lines are descriptive joins. Performance is measured at each model’s native size.\n'
                'No validation-gate filtering. Null calibrations remain undefined; all numerical values and denominators are exported.',
                ha='center', fontsize=10)
    figure.tight_layout(rect=(0, .045, 1, .98))
    figure.savefig(output / 'native_all_curves.pdf')
    figure.savefig(output / 'native_all_curves.png', dpi=180)
    plt.close(figure)


def write_report(artifact, output):
    def interval(row):
        if row['mean'] is None:
            return f"undefined (n=0/{row['n_total']})"
        ci = row['ci95']
        text = f"{row['mean']:.5g}" + (f" [{ci[0]:.5g}, {ci[1]:.5g}]" if ci else '')
        return text + f" (n={row['n']}/{row['n_total']})"

    sizes, seeds = artifact['sizes'], artifact['seeds']
    family_size = len(sizes) - 1
    lines = ['# Multi-size exploratory study', '',
             f'All {len(seeds)} matched seeds and four modes are complete at every declared size '
             f'({", ".join(map(str, sizes))} pixels). Endpoint results are reused unchanged. '
             'The pilot design was fixed after observing the original endpoint results; its exploratory origin is retained.', '',
             'Intervals resample paired network seeds and condition on the fixed scene partition. '
             'Undefined calibrations are retained as nulls; no seed is removed on training performance. '
             'A few tested sizes do not locate a precise threshold or validate a flexible curve. '
             'All measurements and sizes are reported regardless of direction or statistical uncertainty.', '',
             '## Specified native-size curves', '',
             '| Mode / measurement | ' + ' | '.join(f'{s} pixels' for s in sizes) + ' |',
             '|---|' + '---|' * len(sizes)]
    for key, curve in artifact['curves'].items():
        lines.append('| ' + key + ' | ' + ' | '.join(interval(curve['per_size'][str(s)]) for s in sizes) + ' |')
    lines += ['', '## Paired adjacent contrasts', '',
              f'Sign tests use the nonzero paired differences. Holm adjustment covers all {family_size} adjacent contrasts '
              'within each curve, not the collection of all measurements or source conditions. '
              'These are exploratory comparisons: scanning curves does not provide confirmatory evidence. '
              'Other summaries are descriptive.', '',
              '| Curve | Contrast | Mean difference [95% CI] | Two-sided sign p | Holm p | Nonzero / ties |',
              '|---|---|---|---|---|---|']
    for key, curve in artifact['curves'].items():
        for contrast in curve['adjacent_contrasts']:
            test = contrast['sign_test']
            fmt = lambda x: 'undefined' if x is None else f'{x:.5g}'
            lines.append(f"| {key} | {contrast['contrast']} | {interval(contrast['summary'])} | "
                         f"{fmt(test['two_sided_p'])} | {fmt(test['holm_p_within_adjacent_contrasts'])} | "
                         f"{test['n_nonzero']} / {test['n_ties']} |")
    lines += ['', '## Original primary comparison retained', '',
              'The published 27-minus-9 change in the classifier-minus-regressor normalized above-null fraction '
              'retains all original 30 seeds, its original resampling interval, and its original multiplicity family. '
              'It is separate from the matched pilot subset and is not replaced by the new exploratory curves.', '',
              '```json', json.dumps(artifact['original_primary_comparison'], indent=2), '```', '',
              'The fixed-weight cross-size sweep is a separate analysis. Native training-size comparisons combine '
              'training geometry and evaluation geometry; they cannot alone attribute a difference to either. '
              'The summary JSON additionally exports common-valid all-size means and deviations from the '
              'boundary-fraction endpoint chord only for sizes between 9 and 27. Larger sizes are not called '
              'interpolation. Every seed, denominator, and source-file hash is exported.', '']
    (output / 'FINDINGS.md').write_text('\n'.join(lines))


def analyze(source_run, intermediate_run, protocol, output):
    source, intermediate, protocol, output = map(lambda p: Path(p).resolve(),
                                               (source_run, intermediate_run, protocol, output))
    if output == source or source in output.parents or output == intermediate:
        raise ValueError('Output must not modify the historical source or replace the intermediate run root')
    if any(output.glob('*')):
        raise FileExistsError('Use a new/empty analysis output directory; prior summaries are not overwritten')
    hashes = {}
    design = read_json(protocol, hashes)
    plan = comparison_plan(design)
    code_root = Path(__file__).resolve().parents[2]
    for relative, expected in design['scientific_source_sha256'].items():
        path = code_root / relative
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f'Scientific source changed since the protocol: {relative}')
        hashes[str(path)] = actual
    freeze_path = intermediate / 'freeze.json'
    freeze = read_json(freeze_path, hashes)
    frozen_files = freeze['files']
    if frozen_files.get(str(protocol)) != hashes[str(protocol)]:
        raise ValueError('Protocol no longer matches the run freeze')
    for path, expected in frozen_files.items():
        if Path(path).parent == intermediate / 'configs' and sha256(path) != expected:
            raise ValueError(f'Frozen configuration changed: {path}')
    values, metadata = load_complete(source, intermediate, plan, hashes)
    primary = preserve_original_primary(source, hashes)
    seeds, sizes = plan['seeds'], plan['sizes']
    boundaries = plan['boundary_fractions']
    draws = plan['bootstrap_draws']
    bootstrap_seed = plan['bootstrap_seed']
    curves = {}
    for mode in MODES:
        for metric in METRICS:
            if (metric == 'r2' and mode != 'regress') or (metric == 'accuracy' and mode == 'regress'):
                continue
            vector = {size: {s: values[(size, s, mode)][metric] for s in seeds} for size in sizes}
            curves[f'{mode}/{metric}'] = make_curve(vector, seeds, boundaries, draws, bootstrap_seed, sizes)
    gap = {size: {s: values[(size, s, 'classify')]['normalized_threshold_fraction'] -
                    values[(size, s, 'regress')]['normalized_threshold_fraction'] for s in seeds} for size in sizes}
    curves['objective_gap/normalized_threshold_fraction'] = make_curve(gap, seeds, boundaries, draws, bootstrap_seed, sizes)
    hashes[str(Path(__file__).resolve())] = sha256(__file__)
    artifact = dict(study=design['study'],
                    generated_at_utc=datetime.now(timezone.utc).isoformat(), status='complete',
                    protocol_status=design['status'], records=len(metadata), configurations=len(sizes) * len(seeds),
                    seeds=seeds, sizes=sizes, modes=list(MODES), boundary_fractions=boundaries,
                    inference=dict(unit='paired network seed', scene_partition='original fixed partition',
                                   bootstrap_draws=draws, bootstrap_seed=bootstrap_seed,
                                   intervals='percentile 95%; common-valid seed pairs for each adjacent contrast',
                                   multiplicity=f'Holm within each exploratory curve family of {len(sizes)-1} adjacent contrasts; no cross-curve/source familywise claim or confirmatory conclusion',
                                   adjacent_contrast_family_size=len(sizes)-1,
                                   omissions='Only undefined calibrations; all training-performance levels retained',
                                   trend='Observed joins and boundary-fraction chord residuals only; no unrestricted fit'),
                    metric_definitions={k: v[1] for k, v in METRICS.items()},
                    original_primary_comparison=primary, curves=curves, per_network=metadata,
                    provenance=dict(source_run=str(source), intermediate_run=str(intermediate),
                                    protocol=str(protocol), source_files_sha256=hashes,
                                    training_backend='mps; untrained controls use cpu_initialization',
                                    analysis_backend='CPU; numerical probe results copied without recalibration'))
    output.mkdir(parents=True, exist_ok=True)
    (output / 'summary.json').write_text(json.dumps(artifact, indent=2, allow_nan=False) + '\n')
    write_report(artifact, output)
    draw_figures(artifact, output)
    produced = {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()}
    (output / 'manifest.json').write_text(json.dumps(dict(files=produced, protocol_sha256=sha256(protocol),
                                                        analysis_script_sha256=sha256(__file__)), indent=2) + '\n')
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-run', 'intermediate-run', 'protocol', 'output'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    artifact = analyze(args.source_run, args.intermediate_run, args.protocol, args.output)
    print(json.dumps(dict(status=artifact['status'], records=artifact['records'],
                          curves=len(artifact['curves']), output=str(args.output.resolve())), indent=2))


if __name__ == '__main__':
    main()
