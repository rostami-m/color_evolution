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
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'color_confirmation_mpl'))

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
    if seeds != list(range(30, 50)):
        raise ValueError('Fresh confirmation requires exactly seeds 30 through 49')
    if sizes != [9, 15, 21, 27, 45]:
        raise ValueError('Fresh confirmation requires all five specified sizes')
    if sizes != sorted(set(sizes)) or set(sizes) != set(existing) | set(new):
        raise ValueError('Declared training sizes and condition mappings disagree')
    if set(existing) & set(new) or set(new_sizes) != set(new):
        raise ValueError('New training sizes and condition mappings disagree')
    if training['models'] != list(MODES) or training['dilation'] != 1:
        raise ValueError('Expected all four frozen model modes with dilation one')
    if existing or new != {size: f'p{size}_fixed' for size in sizes}:
        raise ValueError('Every confirmation condition must use new training; no historical rows may be reused')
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
    if analysis.get('bootstrap_seed') != 20261203:
        raise ValueError('Confirmation bootstrap seed must be 20261203')
    hypotheses = analysis.get('confirmation_hypotheses', [])
    if [(h['id'], h['expected_direction']) for h in hypotheses] != [
            ('H1', 'positive'), ('H2', 'negative'), ('H3', 'negative'), ('H4', 'positive')]:
        raise ValueError('The prespecified four-hypothesis family differs')
    if analysis.get('control_interaction_modes') != ['untrained', 'regress', 'shuffled']:
        raise ValueError('The three-control family differs')
    return dict(sizes=sizes, seeds=seeds, existing=existing, new=new,
                conditions={**existing, **new}, boundary_fractions=boundaries,
                bootstrap_draws=draws,
                bootstrap_seed=analysis.get('bootstrap_seed', sweep.get('bootstrap_seed', 20261203)))


def summarize(values, seeds, draws=10000, bootstrap_seed=20261203):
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
            done_path = root / 'jobs' / config['id'] / 'done.json'
            if not done_path.is_file():
                missing.append(str(done_path))
            for mode in MODES:
                result = root / 'jobs' / config['id'] / f'{mode}.json'
                if not result.is_file():
                    missing.append(str(result))
                checkpoint = result.with_suffix('.pt')
                if not checkpoint.is_file():
                    missing.append(str(checkpoint))
    if missing:
        raise ValueError(f'Incomplete cohorts: {len(missing)} required files missing; no scientific summary written.\n'
                         + '\n'.join(missing[:20]))
    values, metadata = {}, []
    for size in sizes:
        root = intermediate if size in plan['new'] else source
        for seed in seeds:
            config = configurations[(size, seed)]
            done = read_json(root / 'jobs' / config['id'] / 'done.json', hashes)
            config_digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            if done.get('status') != 'complete' or done.get('models') != list(MODES) or done.get('config_sha256') != config_digest:
                raise ValueError(f'Job completion audit failed: {config["id"]}')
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
    figure.suptitle('Fresh-seed size confirmation: native probes and trained-head performance', y=.99)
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


def holm_family(contrasts, field='holm_p'):
    """Retain the entire prespecified family, including untestable contrasts."""
    order = sorted(range(len(contrasts)), key=lambda i: contrasts[i]['sign_test']['two_sided_p']
                   if contrasts[i]['sign_test']['two_sided_p'] is not None else 1.)
    maximum = 0.
    for rank, index in enumerate(order):
        test = contrasts[index]['sign_test']
        p = test['two_sided_p']
        maximum = max(maximum, (len(contrasts) - rank) * (p if p is not None else 1.))
        test[field] = min(1., maximum) if p is not None else None
        test['holm_family_size'] = len(contrasts)


def paired_linear_contrast(ident, label, terms, seeds, draws, bootstrap_seed, expected_direction):
    """Evaluate linear contrast only on seeds valid for every operand."""
    delta = {seed: sum(coefficient * float(vector[seed]) for coefficient, vector in terms)
             if all(finite(vector[seed]) for _, vector in terms) else None for seed in seeds}
    return dict(id=ident, label=label, expected_direction=expected_direction,
                summary=summarize(delta, seeds, draws, bootstrap_seed),
                sign_test=exact_sign_test(delta.values()))


def confirmation_tests(native, common9, plan):
    seeds, draws, boot = plan['seeds'], plan['bootstrap_draws'], plan['bootstrap_seed']
    native_vector = lambda size, metric: {s: native[(size, s, 'classify')][metric] for s in seeds}
    common = lambda size, mode='classify': common9[(size, mode)]
    specifications = [
        ('H1', 'Classifier common-9 response: 15 minus 9 training pixels',
         [(1., common(15)), (-1., common(9))], 'positive'),
        ('H2', 'Classifier native response: 45 minus 9 pixels',
         [(1., native_vector(45, 'local_BY')), (-1., native_vector(9, 'local_BY'))], 'negative'),
        ('H3', 'Classifier amplitude-based count: 15 minus 9 training pixels',
         [(1., native_vector(15, 'amplitude_opponent_count')), (-1., native_vector(9, 'amplitude_opponent_count'))], 'negative'),
        ('H4', 'Classifier common-9 early gain (15−9) minus later gain (45−15)',
         [(2., common(15)), (-1., common(9)), (-1., common(45))], 'positive')]
    primary = [paired_linear_contrast(ident, label, terms, seeds, draws, boot, direction)
               for ident, label, terms, direction in specifications]
    holm_family(primary)
    controls = []
    for mode in ('untrained', 'regress', 'shuffled'):
        controls.append(paired_linear_contrast(
            f'classify_minus_{mode}', f'Common-9 training-size change (45−9): classifier minus {LABELS[mode]}',
            [(1., common(45)), (-1., common(9)), (-1., common(45, mode)), (1., common(9, mode))],
            seeds, draws, boot, 'unspecified'))
    holm_family(controls)
    for row in primary:
        mean = row['summary']['mean']
        p = row['sign_test']['holm_p']
        row['direction_matches_prediction'] = None if mean is None else (mean > 0 if row['expected_direction'] == 'positive' else mean < 0)
        balance = row['sign_test']['n_positive'] - row['sign_test']['n_negative']
        row['sign_balance_matches_prediction'] = None if not row['sign_test']['n_nonzero'] else (balance > 0 if row['expected_direction'] == 'positive' else balance < 0)
        row['two_sided_holm_below_005'] = None if p is None else p < .05
    return dict(primary_family=primary, secondary_control_interaction_family=controls,
                interpretation='Exact sign tests concern the balance of positive versus negative nonzero paired differences; bootstrap intervals estimate the mean. The two inferential summaries need not agree. H4 compares unequal size intervals (6 versus 30 pixels); it is not an equivalence test, fitted saturation law, or location estimate for a plateau.')


def load_common9(sweep_rows, sweep_summary, run, design, plan, native, hashes):
    """Require the entire sweep and verify provenance before selecting common9."""
    rows = read_json(sweep_rows, hashes)
    summary = read_json(sweep_summary, hashes)
    if not isinstance(summary, dict) or summary.get('status') != 'complete':
        raise ValueError('Frozen sweep is not complete')
    if summary.get('protocol_sha256') != sha256(run / 'protocol.json'):
        raise ValueError('Sweep summary describes a different protocol')
    if summary.get('source_run') != str(run) or summary.get('n_source_networks') != 400 or summary.get('n_sweep_rows') != 8800:
        raise ValueError('Sweep summary run or complete-cohort counts disagree')
    if summary.get('frozen_sweep_rows_sha256') != sha256(sweep_rows):
        raise ValueError('Raw sweep checksum differs from its completed summary')
    if summary.get('native_compatibility', {}).get('passed') is not True:
        raise ValueError('Sweep native compatibility audit did not pass')
    source_hashes = summary.get('source_hashes', {})
    for size in plan['sizes']:
        for seed in plan['seeds']:
            for mode in MODES:
                for extension in ('json', 'pt'):
                    path = run / 'jobs' / f'E1_p{size}_fixed_s{seed:02d}' / f'{mode}.{extension}'
                    current = sha256(path)
                    if source_hashes.get(str(path)) != current:
                        raise ValueError(f'Native source is missing from or changed since the completed sweep: {path}')
                    hashes[str(path)] = current
    if not isinstance(rows, list):
        raise ValueError('Sweep rows must be a list')
    geometries = [tuple(g) for g in design['frozen_sweep']['probe_geometries']]
    axes = design['frozen_sweep']['axes']
    expected = {(size, seed, mode, probe, dilation, axis)
                for size in plan['sizes'] for seed in plan['seeds'] for mode in MODES
                for probe, dilation in geometries for axis in axes}
    observed, common, max_native_error = set(), {}, 0.
    classifier_sweep = {}
    checkpoint_hashes = {}
    for row in rows:
        size = row['training_patch_size']
        seed, mode = row['seed'], row['mode']
        key = (size, seed, mode, row['patch_size'], row['dilation'], row['axis'])
        if key in observed or key not in expected:
            raise ValueError(f'Duplicate or unexpected sweep identity: {key}')
        observed.add(key)
        condition = plan['conditions'][size]
        if row['source_condition'] != condition or row['target_size'] != row['patch_size'] // 3:
            raise ValueError('Sweep source condition or geometry differs')
        checkpoint = (run / 'jobs' / f'E1_{condition}_s{seed:02d}' / f'{mode}.pt').resolve()
        if Path(row['source_checkpoint']).resolve() != checkpoint:
            raise ValueError('Sweep checkpoint came from a different run')
        if str(checkpoint) not in checkpoint_hashes:
            checkpoint_hashes[str(checkpoint)] = sha256(checkpoint)
        if checkpoint_hashes[str(checkpoint)] != row['source_checkpoint_sha256']:
            raise ValueError('Checkpoint changed since the sweep')
        if row.get('source_config', {}).get('seed') != seed or row['source_config'].get('patch_size') != size:
            raise ValueError('Sweep source configuration differs')
        local = row['metrics']['local_target']['normalized_shift']
        if local is not None and not finite(local):
            raise ValueError('Nonfinite sweep calibration must be represented by null')
        if row['patch_size'] == 9 and row['dilation'] == 1 and row['axis'] == 'BY':
            common.setdefault((size, mode), {})[seed] = local
        if mode == 'classify' and row['axis'] == 'BY':
            classifier_sweep[(size, row['patch_size'], row['dilation'], seed)] = local
        if row['patch_size'] == size and row['dilation'] == 1:
            original = native[(size, seed, mode)]['local_' + row['axis']]
            if finite(local) != finite(original):
                raise ValueError('Native sweep/source calibration validity mismatch')
            if finite(local):
                error = abs(float(local) - float(original))
                max_native_error = max(max_native_error, error)
                if not np.isclose(float(local), float(original), atol=1e-6, rtol=1e-5):
                    raise ValueError('Native sweep/source response mismatch exceeds the audited tolerance')
    if observed != expected:
        raise ValueError(f'Incomplete sweep: {len(expected - observed)} missing rows')
    hashes.update(checkpoint_hashes)
    probe_sizes = [p for p, d in geometries if d == 1]
    joint = [s for s in plan['seeds'] if all(finite(classifier_sweep[(t, p, 1, s)])
             for t in plan['sizes'] for p in probe_sizes)]
    matrix = {str(t): {str(p): summarize({s: classifier_sweep[(t, p, 1, s)] if s in joint else None
                                        for s in plan['seeds']}, plan['seeds'], plan['bootstrap_draws'], plan['bootstrap_seed'])
                      for p in probe_sizes} for t in plan['sizes']}
    support = {}
    for training_size in (9, 45):
        valid = [s for s in plan['seeds'] if all(finite(classifier_sweep[(training_size, p, d, s)]) for p, d in geometries)]
        support[str(training_size)] = {f'{p}/d{d}': summarize(
            {s: classifier_sweep[(training_size, p, d, s)] if s in valid else None for s in plan['seeds']},
            plan['seeds'], plan['bootstrap_draws'], plan['bootstrap_seed']) for p, d in geometries}
    descriptive_sweep = dict(training_sizes=plan['sizes'], probe_sizes=probe_sizes,
                             matrix_joint_valid_seeds=joint, classifier_matrix=matrix,
                             geometry_controls=support)
    return common, dict(rows=len(rows), expected_rows=len(expected),
                        native_max_absolute_error=max_native_error,
                        sweep_summary=str(Path(sweep_summary).resolve()),
                        checkpoint_count=len(checkpoint_hashes)), descriptive_sweep


def pilot_comparison(pilot_path, curves, common_curves, hashes):
    pilot = read_json(pilot_path, hashes)
    if pilot['seeds'] != list(range(10)) or pilot['sizes'] != [9, 15, 21, 27, 45]:
        raise ValueError('Expected complete original ten-seed pilot summary')
    comparison = {}
    for key, curve in curves.items():
        old = pilot['curves'][key]
        comparison[key] = {str(size): dict(pilot=old['per_size'][str(size)],
                                         fresh_confirmation=curve['per_size'][str(size)]) for size in pilot['sizes']}
    return dict(status='descriptive_only', pooled=False, pilot_seeds=pilot['seeds'],
                note='Pilot selected these hypotheses. Fresh seeds provide separate confirmation; no pilot observations enter confirmation tests or intervals. Common-probe pilot figures are separate; no historical common-probe value is inferred from native responses.',
                native_curves=comparison)


def draw_confirmation(artifact, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(zip(MODES, ['#777777', '#167b9b', '#bc581e', '#9656a3']))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.7))
    sizes = artifact['sizes']
    for mode in MODES:
        curve = artifact['common9_curves'][mode]
        rows = [curve['common_valid_all_sizes']['per_size'][str(size)] for size in sizes]
        means = [r['mean'] if r['mean'] is not None else np.nan for r in rows]
        cis = np.array([r['ci95'] if r['ci95'] is not None else [np.nan, np.nan] for r in rows])
        axes[0].plot(sizes, means, 'o-', color=colors[mode], label=f"{LABELS[mode]} (n={curve['common_valid_all_sizes']['n']})", markersize=4)
        axes[0].vlines(sizes, cis[:, 0], cis[:, 1], color=colors[mode], lw=1)
    axes[0].set(title='A  Same 9×9 probe, different training sizes', xlabel='Training patch width (pixels)',
                ylabel='Local calibrated blue–yellow response', xticks=sizes)
    axes[0].legend(frameon=False, fontsize=9)
    contrasts = artifact['confirmation']['primary_family']
    # H3 has count units; display each contrast on its own x axis to avoid
    # presenting incomparable response/count units as one common scale.
    axes[1].remove()
    grid = fig.add_gridspec(4, 2, left=.565, right=.97, top=.89, bottom=.20, hspace=.7)
    shortlabels = ['H1  Common-9 gain: 15−9', 'H2  Native response: 45−9',
                   'H3  Amplitude-based count: 15−9', 'H4  Early gain minus later gain']
    for index, (row, label) in enumerate(zip(contrasts, shortlabels)):
        ax = fig.add_subplot(grid[index, :])
        summary = row['summary']
        mean, ci = summary['mean'], summary['ci95']
        ax.axvline(0, color='#bbbbbb', lw=.8)
        if mean is not None:
            ax.plot(mean, 0, 'o', color='#167b9b', ms=4)
            if ci:
                ax.hlines(0, ci[0], ci[1], color='#167b9b', lw=2)
        p = row['sign_test']['holm_p']
        ptext = 'undefined' if p is None else f'{p:.3g}'
        ax.set(title=f"{label}; n={summary['n']}; Holm p={ptext}", yticks=[])
        ax.set_ylim(-.5, .5)
        ax.spines[['left', 'right', 'top']].set_visible(False)
        ax.tick_params(axis='x', labelsize=9)
    axes[0].spines[['right', 'top']].set_visible(False)
    axes[0].axhline(0, color='#bbbbbb', lw=.6)
    fig.suptitle('Fresh-seed confirmation: common-probe responses and prespecified contrasts', y=.99)
    fig.text(.5, .045, 'Means with descriptive 95% paired-seed bootstrap intervals; fixed scene partition.\n'
             'Left: common-valid seeds across all five sizes within each mode. Right: common-valid seeds per contrast.\n'
             'H1–H4 form one Holm family; H4 compares unequal intervals and does not establish equivalence or an exact plateau.',
             ha='center', fontsize=9)
    fig.subplots_adjust(left=.075, right=.48, top=.88, bottom=.20)
    fig.savefig(output / 'confirmation_common_probe.pdf')
    fig.savefig(output / 'confirmation_common_probe.png', dpi=180)
    plt.close(fig)


def draw_geometry(artifact, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = dict(zip(MODES, ['#777777', '#167b9b', '#bc581e', '#9656a3']))
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    sizes = artifact['sizes']
    def line(ax, xs, summaries, label, color, style='o-'):
        means = [r['mean'] if r['mean'] is not None else np.nan for r in summaries]
        cis = np.array([r['ci95'] if r['ci95'] is not None else [np.nan, np.nan] for r in summaries])
        ax.plot(xs, means, style, color=color, label=label, markersize=4)
        ax.vlines(xs, cis[:, 0], cis[:, 1], color=color, linewidth=1)
    for mode in MODES:
        curve = artifact['common9_curves'][mode]['common_valid_all_sizes']
        line(axes[0, 0], sizes, [curve['per_size'][str(s)] for s in sizes],
             f"{LABELS[mode]} (n={curve['n']})", colors[mode])
    axes[0, 0].set(title='A  Common 9×9 probe: all model modes', xlabel='Training patch width',
                   ylabel='Local calibrated BY response', xticks=sizes)
    axes[0, 0].legend(frameon=False, fontsize=9)
    sweep = artifact['classifier_sweep']
    matrix = sweep['classifier_matrix']
    n = len(sweep['matrix_joint_valid_seeds'])
    line(axes[0, 1], sizes, [matrix[str(s)][str(s)] for s in sizes], 'Native-size probe', '#167b9b')
    line(axes[0, 1], sizes, [matrix[str(s)]['9'] for s in sizes], 'Common 9×9 probe', '#bc581e')
    axes[0, 1].set(title=f'B  Classifier: separate training and test size (n={n})',
                   xlabel='Training patch width', ylabel='Local calibrated BY response', xticks=sizes)
    axes[0, 1].legend(frameon=False, fontsize=9)
    probes = sweep['probe_sizes']
    array = np.array([[matrix[str(t)][str(p)]['mean'] if matrix[str(t)][str(p)]['mean'] is not None else np.nan for p in probes] for t in sizes])
    finite_values = array[np.isfinite(array)]
    bound = float(np.max(np.abs(finite_values))) if len(finite_values) else 1.
    bound = max(bound, 1e-8)
    heat = axes[1, 0].imshow(array, cmap='RdBu_r', vmin=-bound, vmax=bound, aspect='auto')
    axes[1, 0].set(title=f'C  Classifier training × probe matrix (n={n})',
                   xlabel='Probe patch width (dilation 1)', ylabel='Training patch width',
                   xticks=range(len(probes)), xticklabels=probes, yticks=range(len(sizes)), yticklabels=sizes)
    for i in range(len(sizes)):
        for j in range(len(probes)):
            value = array[i, j]
            text = 'undefined' if not np.isfinite(value) else f'{value:.3f}'
            axes[1, 0].text(j, i, text, ha='center', va='center', fontsize=8,
                            color='white' if np.isfinite(value) and abs(value) > .65*bound else 'black')
    fig.colorbar(heat, ax=axes[1, 0], fraction=.05, pad=.02, label='Local calibrated BY response')
    matched = [(9, 1), (27, 3), (45, 5), (63, 7), (81, 9)]
    for t, color in [(9, '#167b9b'), (45, '#bc581e')]:
        controls = sweep['geometry_controls'][str(t)]
        valid_n = controls['9/d1']['n']
        line(axes[1, 1], probes, [controls[f'{p}/d1'] for p in probes],
             f'{t}-trained: fixed d1 (n={valid_n})', color)
        line(axes[1, 1], [p for p, d in matched], [controls[f'{p}/d{d}'] for p, d in matched],
             f'{t}-trained: proportional support', color, 's--')
    axes[1, 1].set(title='D  Fixed weights: stimulus size and relative support',
                   xlabel='Probe patch width', ylabel='Local calibrated BY response', xticks=probes)
    axes[1, 1].legend(frameon=False, fontsize=8)
    for ax in [axes[0, 0], axes[0, 1], axes[1, 1]]:
        ax.spines[['right', 'top']].set_visible(False)
        ax.axhline(0, color='#bbbbbb', linewidth=.6)
    fig.suptitle('Fresh seeds distinguish learned changes from evaluation geometry', y=.995)
    fig.text(.5, .015, 'Means and descriptive 95% seed-bootstrap intervals; all comparisons condition on the original scene partition.\n'
             'A: joint-valid seeds across training sizes within each mode. B/C: the same seeds across the full classifier matrix.\n'
             'D: joint-valid seeds across probes within each training condition. Proportional dilation: 1, 3, 5, 7, 9 at widths 9, 27, 45, 63, 81.\n'
             'Exact support matching is a model-geometry check; 15 and 21 are not assigned rounded support-matched dilations.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .105, 1, .98))
    fig.savefig(output / 'size_geometry_separation.pdf')
    fig.savefig(output / 'size_geometry_separation.png', dpi=180)
    plt.close(fig)


def write_report(artifact, output):
    def interval(row):
        if row['mean'] is None:
            return f"undefined (n=0/{row['n_total']})"
        ci = row['ci95']
        text = f"{row['mean']:.5g}" + (f" [{ci[0]:.5g}, {ci[1]:.5g}]" if ci else '')
        return text + f" (n={row['n']}/{row['n_total']})"
    fmt = lambda x: 'undefined' if x is None else f'{x:.5g}'
    sizes, seeds = artifact['sizes'], artifact['seeds']
    lines = ['# Fresh-seed confirmation of the size sweep', '',
             f'All {len(seeds)} fresh matched seeds (30–49), all four model modes, and all five training sizes '
             f'({", ".join(map(str, sizes))} pixels) are complete: 100 configurations and 400 network records. '
             'Every size was newly trained. The pilot motivated the hypotheses; none of its observations is pooled into these tests.', '',
             'Intervals condition on the fixed scene partition and resample network seeds. Undefined calibration values remain null; '
             'every denominator is reported. No training-performance gate selects seeds. A confirmation on new seeds tests network-level '
             'reproducibility under the same data split, not generalization to new scenes or biological systems.', '',
             '## Prespecified confirmation family', '',
             'Four two-sided exact paired sign tests, with Holm adjustment across all four. Expected directions were specified before '
             'these seeds were trained. Sign tests describe the balance of positive versus negative nonzero differences; bootstrap intervals '
             'describe mean differences. A small adjusted p-value alone does not establish the predicted direction.', '',
             '| Hypothesis | Mean difference [95% CI] | Expected direction | Two-sided sign p | Holm p | Positive / negative / ties |',
             '|---|---|---|---|---|---|']
    for row in artifact['confirmation']['primary_family']:
        test = row['sign_test']
        lines.append(f"| {row['id']}: {row['label']} | {interval(row['summary'])} | {row['expected_direction']} | "
                     f"{fmt(test['two_sided_p'])} | {fmt(test['holm_p'])} | {test['n_positive']} / {test['n_negative']} / {test['n_ties']} |")
    lines += ['', 'H4 tests whether the gain from 9 to 15 exceeds the subsequent gain from 15 to 45. '
              'These intervals span 6 and 30 pixels, respectively. A positive result means the early change exceeds the later change. '
              'Interpreted alongside H1 and the complete curve, this can support an early concentration of an increase. '
              'It alone does not establish monotonic growth, a precise transition, asymptote, or equivalence of larger sizes.', '',
              '## Secondary control interactions', '',
              'The common-9 response change from 9 to 45 training pixels is compared between classifier and each control. '
              'The three two-sided tests form a separate Holm family. Their direction is not assumed.', '',
              '| Interaction | Mean difference [95% CI] | Two-sided sign p | Holm p | Positive / negative / ties |',
              '|---|---|---|---|---|']
    for row in artifact['confirmation']['secondary_control_interaction_family']:
        test = row['sign_test']
        lines.append(f"| {row['label']} | {interval(row['summary'])} | {fmt(test['two_sided_p'])} | "
                     f"{fmt(test['holm_p'])} | {test['n_positive']} / {test['n_negative']} / {test['n_ties']} |")
    lines += ['', '## Common 9×9 probe: all four model modes', '',
              'Table uses seeds valid at every training size within each mode; per-size available-case summaries are also retained in JSON.', '',
              '| Mode | ' + ' | '.join(f'{s} pixels' for s in sizes) + ' |', '|---|' + '---|' * len(sizes)]
    for mode, curve in artifact['common9_curves'].items():
        lines.append('| ' + LABELS[mode] + ' | ' + ' | '.join(interval(curve['common_valid_all_sizes']['per_size'][str(s)]) for s in sizes) + ' |')
    lines += ['', '## All specified native measurements', '',
              '| Mode / measurement | ' + ' | '.join(f'{s} pixels' for s in sizes) + ' |', '|---|' + '---|' * len(sizes)]
    for key, curve in artifact['curves'].items():
        lines.append('| ' + key + ' | ' + ' | '.join(interval(curve['per_size'][str(s)]) for s in sizes) + ' |')
    lines += ['', 'The JSON also retains all common-valid summaries, per-seed values, descriptive endpoint-chord residuals at 15 and 21, '
              'and exploratory adjacent comparisons. These additional comparisons cannot substitute for the prespecified confirmation family. '
              'There is no across-measurement correction for those exploratory tables.', '',
              '## Pilot versus confirmation', '',
              'The native pilot and fresh-seed summaries are paired by measurement and size in summary.json under pilot_comparison. '
              'They are descriptive cohort comparisons without pooled estimates or follow-up selection based on favorable p-values. '
              'The complete ten-seed pilot remains available as the source artifact.', '',
              '## Original primary comparison retained', '',
              'The original 30-seed 27-minus-9 change in classifier-minus-regressor normalized above-null fraction retains its '
              'original interval and multiplicity adjustment. It is neither replaced nor pooled with this extension.', '',
              '```json', json.dumps(artifact['original_primary_comparison'], indent=2), '```', '',
              'Native-size curves combine training and evaluation geometry. Common-probe comparisons hold evaluation size fixed. '
              'Frozen-weight size sweeps test evaluation geometry within each network. This separation is needed before interpreting '
              'a declining native response as weaker learning. Checkpoint hashes, source checks, and native/sweep numerical compatibility '
              'are recorded in the exported provenance.', '']
    (output / 'FINDINGS.md').write_text('\n'.join(lines))


def analyze(source_run, intermediate_run, protocol, output, sweep_rows, sweep_summary, pilot_summary):
    source, intermediate, protocol, output = map(lambda p: Path(p).resolve(),
                                               (source_run, intermediate_run, protocol, output))
    if output == source or source in output.parents or output == intermediate:
        raise ValueError('Output must not modify historical data or replace the confirmation run root')
    if any(output.glob('*')):
        raise FileExistsError('Use a new/empty analysis output directory; prior summaries are not overwritten')
    hashes = {}
    design = read_json(protocol, hashes)
    plan = comparison_plan(design)
    inputs = design['inputs']
    if source != Path(inputs['source_run']).resolve():
        raise ValueError('Historical source run differs from the protocol')
    if Path(pilot_summary).resolve() != Path(inputs['pilot_summary']).resolve():
        raise ValueError('Pilot summary path differs from the protocol')
    if sha256(pilot_summary) != inputs['pilot_artifact_sha256']['analysis/summary.json']:
        raise ValueError('Pilot summary changed since the confirmation protocol')
    code_root = Path(__file__).resolve().parents[2]
    for relative, expected in design['scientific_source_sha256'].items():
        path = code_root / relative
        if sha256(path) != expected:
            raise ValueError(f'Scientific source changed since the protocol: {relative}')
        hashes[str(path)] = expected
    freeze_path = intermediate / 'freeze.json'
    freeze = read_json(freeze_path, hashes)
    frozen_files = freeze['files']
    if frozen_files.get(str(protocol)) != hashes[str(protocol)]:
        raise ValueError('Protocol no longer matches the run freeze')
    # Every frozen source/configuration is checked, not only the analyzer.
    # Large prepared inputs are verified by the queue and sweep verifier; their
    # hashes remain in freeze.json and are not silently replaced here.
    for path, expected in frozen_files.items():
        file = Path(path)
        if file.suffix in ('.py', '.json') and (code_root in file.parents or intermediate / 'configs' == file.parent):
            if sha256(file) != expected:
                raise ValueError(f'Frozen source or configuration changed: {path}')
            hashes[path] = expected
    values, metadata = load_complete(source, intermediate, plan, hashes)
    primary = preserve_original_primary(source, hashes)
    seeds, sizes, boundaries = plan['seeds'], plan['sizes'], plan['boundary_fractions']
    draws, boot = plan['bootstrap_draws'], plan['bootstrap_seed']
    curves = {}
    for mode in MODES:
        for metric in METRICS:
            if (metric == 'r2' and mode != 'regress') or (metric == 'accuracy' and mode == 'regress'):
                continue
            vector = {size: {s: values[(size, s, mode)][metric] for s in seeds} for size in sizes}
            curves[f'{mode}/{metric}'] = make_curve(vector, seeds, boundaries, draws, boot, sizes)
    gap = {size: {s: values[(size, s, 'classify')]['normalized_threshold_fraction'] -
                    values[(size, s, 'regress')]['normalized_threshold_fraction'] for s in seeds} for size in sizes}
    curves['objective_gap/normalized_threshold_fraction'] = make_curve(gap, seeds, boundaries, draws, boot, sizes)
    common9, sweep_audit, sweep_descriptive = load_common9(sweep_rows, sweep_summary, intermediate, design, plan, values, hashes)
    common_curves = {mode: make_curve({size: common9[(size, mode)] for size in sizes}, seeds, boundaries, draws, boot, sizes) for mode in MODES}
    inference = confirmation_tests(values, common9, plan)
    pilot = pilot_comparison(pilot_summary, curves, common_curves, hashes)
    hashes[str(Path(__file__).resolve())] = sha256(__file__)
    artifact = dict(study=design['study'], generated_at_utc=datetime.now(timezone.utc).isoformat(), status='complete',
                    protocol_status=design['status'], records=len(metadata), configurations=len(sizes) * len(seeds),
                    seeds=seeds, sizes=sizes, modes=list(MODES), boundary_fractions=boundaries,
                    inference=dict(unit='paired network seed', scene_partition='original fixed partition',
                                   bootstrap_draws=draws, bootstrap_seed=boot,
                                   intervals='percentile 95%; common-valid seed pairs for each contrast',
                                   multiplicity='Primary H1–H4: Holm across four. Secondary control interactions: separate Holm across three. Remaining adjacent contrasts are exploratory within-curve families, with no cross-curve confirmatory claim.',
                                   omissions='Only undefined calibrations; all training-performance levels retained',
                                   trend='No unrestricted fitted curve or plateau-equivalence claim'),
                    metric_definitions={k: v[1] for k, v in METRICS.items()},
                    original_primary_comparison=primary, curves=curves, common9_curves=common_curves,
                    confirmation=inference, pilot_comparison=pilot, per_network=metadata, classifier_sweep=sweep_descriptive,
                    provenance=dict(source_run=str(source), confirmation_run=str(intermediate),
                                    protocol=str(protocol), source_files_sha256=hashes, sweep_audit=sweep_audit,
                                    training_backend='mps; untrained controls use cpu_initialization',
                                    analysis_backend='CPU; audited unchanged probe/calibration definitions'))
    output.mkdir(parents=True, exist_ok=True)
    (output / 'summary.json').write_text(json.dumps(artifact, indent=2, allow_nan=False) + '\n')
    write_report(artifact, output)
    draw_figures(artifact, output)
    draw_confirmation(artifact, output)
    draw_geometry(artifact, output)
    produced = {p.name: sha256(p) for p in sorted(output.iterdir()) if p.is_file()}
    (output / 'manifest.json').write_text(json.dumps(dict(files=produced, protocol_sha256=sha256(protocol),
                                                        analysis_script_sha256=sha256(__file__)), indent=2) + '\n')
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source-run', 'intermediate-run', 'protocol', 'output', 'sweep-rows', 'sweep-summary', 'pilot-summary'):
        parser.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    artifact = analyze(args.source_run, args.intermediate_run, args.protocol, args.output,
                       args.sweep_rows, args.sweep_summary, args.pilot_summary)
    print(json.dumps(dict(status=artifact['status'], records=artifact['records'],
                          curves=len(artifact['curves']), output=str(args.output.resolve())), indent=2))


if __name__ == '__main__':
    main()
