#!/usr/bin/env python3
"""Extract the declared Vision Research evidence without altering source runs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True, type=Path)
    parser.add_argument('--source-code', required=True, type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    run, code, out = args.source_run, args.source_code, args.output
    for name in ('source_data', 'code', 'checkpoints', 'configs/main', 'configs/sensitivity'):
        (out/name).mkdir(parents=True, exist_ok=True)
    data = json.loads((run/'analysis/summary.json').read_text())
    keep = lambda c: c['family'] == 'core' or (c['family'] == 'support' and c['patch_size'] == 27)
    conditions = [c for c in data['conditions'] if keep(c)]
    selected = {c['condition'] for c in conditions}
    main_conditions = {f'S0_p{p}_d{d}' for p, d in ((9, 1), (15, 1), (27, 1), (27, 3))}
    wide = []
    for row in data['per_network']:
        if row['condition'] in selected:
            wide.append({k: v for k, v in row.items() if k != 'metrics'} | row['metrics'])
    write_csv(out/'source_data/network_measurements.csv', wide)
    group_rows = []
    for g in data['measurements'].values():
        if g['condition'] not in selected:
            continue
        for metric, s in g['metrics'].items():
            group_rows.append(dict(condition=g['condition'], partition=g['partition'],
                mode=g['mode'], patch_size=g['patch_size'], dilation=g['dilation'],
                metric=metric, mean=s['mean'], median=s['median'], n=s['n'],
                n_total=s['n_total'], undefined_seeds=';'.join(map(str, s['undefined_seeds']))))
    write_csv(out/'source_data/group_summary.csv', group_rows)
    fixed = []
    for row in data['probe_summaries']:
        if (row['condition'] == 'S0_p9_d1' and row['mode'] == 'classify'
                and row['family'] == 'cross_geometry' and row['patch_size'] in (9, 15, 27)
                and (row['dilation'] == 1 or (row['patch_size'] == 27 and row['dilation'] == 3))):
            meta = {k: v for k, v in row.items() if k != 'summary'}
            for seed, value in row['summary']['values_by_seed'].items():
                fixed.append(meta | dict(seed=seed, value=value))
    write_csv(out/'source_data/fixed_weights_probe_measurements.csv', fixed)
    contrasts = list(csv.DictReader((run/'analysis/planned_contrasts.csv').open()))
    write_csv(out/'source_data/support27_contrasts.csv',
              [r for r in contrasts if r['family'] == 'support27'])
    write_csv(out/'source_data/normalized_contrasts.csv',
              [r for r in contrasts if r['family'] == 'normalized'])
    write_csv(out/'source_data/factorial_control_contrasts.csv',
              [r for r in contrasts if r['family'] in ('factorial_two_way', 'factorial_three_way')])
    (out/'source_data/retained_contrast_families.json').write_text(json.dumps(
        {k: data['inference'][k] for k in ('support27', 'normalized', 'factorial_two_way', 'factorial_three_way')},
        indent=2) + '\n')
    lookup = {c['condition']: c for c in data['conditions']}
    factorial_rows = []
    for row in data['per_network']:
        c = lookup[row['condition']]
        if (row['mode'] == 'classify' and row['seed'] in range(60, 70)
                and c['partition'] in ('S0', 'S2') and c['patch_size'] in (27, 45)
                and c['family'] in ('core', 'support', 'factorial')):
            factorial_rows.append({k: c[k] for k in ('condition', 'partition', 'patch_size', 'dilation', 'padding_mode', 'noise')}
                | dict(seed=row['seed'], mode=row['mode'])
                | {k: row['metrics'][k] for k in ('common9_local_BY', 'amplitude_opponent_count')})
    write_csv(out/'source_data/factorial_control_measurements.csv', factorial_rows)
    # Retain the exact uniform-cone responses behind the supporting functional claim.
    functional_conditions = {'S0_p9_d1', 'S0_p27_d1', 'S2_p9_d1', 'S2_p27_d1'}
    raw_cones = {}
    with (run/'probes/functional.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['source_condition'] in functional_conditions and row['pattern'] == 'uniform' and row['axis'] in ('L', 'M', 'S'):
                key = (row['source_condition'], row['mode'], row['seed'])
                raw_cones.setdefault(key, {})[row['axis']] = row['metrics']['conv1_pre_relu']['center_odd_half_difference']
    unit_rows = []
    for (condition, mode, seed), axes in sorted(raw_cones.items()):
        for unit in range(8):
            unit_rows.append(dict(condition=condition, mode=mode, seed=seed, unit=unit,
                                 **{axis: axes[axis][unit] for axis in ('L', 'M', 'S')}))
    write_csv(out/'source_data/uniform_cone_responses.csv', unit_rows)
    write_csv(out/'source_data/uniform_cone_sign_counts.csv',
        [r for r in data['functional_diagnostics']['per_network_cone_sign_counts']
         if r['condition'] in functional_conditions and r['layer'] == 'conv1_pre_relu'])
    source_manifest = dict(schema_version=1,
        purpose='Focused size and contextual-response revision; other completed size points retained as sensitivity evidence.',
        source_study=data['study'], source_protocol_sha256=data['protocol_sha256'],
        source_analysis_sha256=sha(run/'analysis/summary.json'),
        statistics='Descriptive means use all finite seeds for each measurement. Contrasts retain original paired complete-case seeds and the original eight-test support27 Holm family. No new selected-size hypothesis tests.',
        experimental_unit='Training seed within scene partition; the four partitions share scenes and are not pooled.',
        main_conditions=sorted(main_conditions), main_seeds=list(range(60, 80)),
        conditions=conditions,
        reference_gray_lms=json.loads((run/'probes/summary.json').read_text())['reference_gray_lms'],
        partitions=json.loads((run/'design.json').read_text())['partitions'],
        source_files={})
    for condition in conditions:
        for seed in condition['seeds']:
            job = f"E1_{condition['condition']}_s{seed:02d}"
            src = run/'jobs'/job
            dst = out/'configs'/('main' if condition['condition'] in main_conditions else 'sensitivity')/f'{job}.json'
            shutil.copy2(src/'config.json', dst)
            source_manifest['source_files'][str(dst.relative_to(out))] = sha(dst)
            if condition['condition'] in main_conditions:
                shutil.copytree(src, out/'checkpoints/jobs'/job, dirs_exist_ok=True)
    shutil.copytree(run/'nulls', out/'checkpoints/nulls', dirs_exist_ok=True)
    # These are the scientific modules used by the completed experiments, not a new implementation.
    shutil.copytree(code/'revision', out/'code/revision', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for filename in ('LICENSE', 'pyproject.toml', 'requirements.txt'):
        shutil.copy2(code/filename, out/'code'/filename)
    shutil.copytree(code/'published_results', out/'code/published_results', dirs_exist_ok=True)
    (out/'code/scripts').mkdir(exist_ok=True)
    for filename in ('reproduce.py', 'plot_study.py', 'plot_illusion_guide.py', 'reanalyze.py',
                     'plot_scale.py', 'plot_main.py', 'plot_illusions.py'):
        shutil.copy2(code/'scripts'/filename, out/'code/scripts'/filename)
    shutil.copytree(code/'scripts/reanalysis', out/'code/scripts/reanalysis', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copytree(code/'reproducibility/scale_diagnostics', out/'code/reproducibility/scale_diagnostics',
                    dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '*.png', '*.pdf', 'FINDINGS.md', 'README.md', 'PUBLICATION_PATHS.json'))
    diag = out/'code/reproducibility/scale_diagnostics'
    (diag/'manifest.json').write_text(json.dumps(dict(
        note='Focused evidence export: original numerical diagnostics and implementation unchanged; obsolete publication-path notes and rendered figures excluded.',
        original_manifest_sha256=sha(code/'reproducibility/scale_diagnostics/manifest.json'),
        sha256={p.name: sha(p) for p in sorted(diag.iterdir()) if p.is_file() and p.name != 'manifest.json'}), indent=2) + '\n')
    # Preserve just the pure geometry/projection functions, before orchestration for other experiments.
    source = (code/'scripts/scale_mechanism/probes.py').read_text()
    source = source[:source.index('\ndef diagnostic_selected(')]
    (out/'code/geometry_probes.py').write_text(source)
    source_manifest['geometry_probe_function_source_sha256'] = sha(code/'scripts/scale_mechanism/probes.py')
    source_manifest['geometry_probe_extraction'] = 'Original module prefix before diagnostic_selected; scientific function bodies unchanged.'
    for path in sorted((out/'source_data').iterdir()):
        if not path.is_file() or path.name == 'manifest.json':
            continue
        source_manifest['source_files'][str(path.relative_to(out))] = sha(path)
    (out/'source_data/manifest.json').write_text(json.dumps(source_manifest, indent=2) + '\n')
    print(json.dumps(dict(records=len(wide), main_jobs=len(list((out/'checkpoints/jobs').glob('*'))),
                          configurations=sum(len(c['seeds']) for c in conditions)), indent=2))


if __name__ == '__main__':
    main()
