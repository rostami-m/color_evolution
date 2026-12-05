#!/usr/bin/env python3
"""Re-evaluate the retained S0 checkpoints and compare with exported signed probe data."""
import argparse
import csv
import json
from pathlib import Path
import sys
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'code'))
import geometry_probes as gp
import numpy as np
import torch
from revision.models import make_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, default=root/'checkpoints')
    parser.add_argument('--source', type=Path, default=root/'source_data')
    parser.add_argument('--output', type=Path, default=root/'checkpoint_verification.json')
    args = parser.parse_args()
    source = list(csv.DictReader((args.source/'network_measurements.csv').open()))
    manifest = json.loads((args.source/'manifest.json').read_text())
    gray = np.asarray(manifest['reference_gray_lms'], float)
    failures, comparisons, undefined, max_error = [], 0, 0, 0.
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)
    rows = [r for r in source if r['condition'] in manifest['main_conditions']]
    for row in rows:
        filename = args.checkpoints/'jobs'/f"E1_{row['condition']}_s{int(row['seed']):02d}"/f"{row['mode']}.pt"
        ck = torch.load(filename, map_location='cpu', weights_only=True)
        net = make_model(ck['config'], int(row['seed']), objective='regress' if row['mode'] == 'regress' else 'classify')
        net.load_state_dict(ck['state_dict'], strict=True)
        net.eval()
        for prefix, p, t, d in [('common9', 9, 3, 1),
                ('reference_gray_native', int(row['patch_size']), int(row['patch_size'])//3, int(row['dilation']))]:
            altered = gp.altered(net, p, t, d)
            for axis, vector in gp.AXES.items():
                actual = gp.probe(altered, gray, vector)
                for scope, field in [('local', 'local_target'), ('global', 'global_representation'),
                                     ('boundary', 'local_boundary'), ('interior', 'local_interior')]:
                    key = f'{prefix}_{scope}_{axis}'
                    expected = None if not row[key] else float(row[key])
                    got = actual[field]['normalized_shift'] if actual[field] is not None else None
                    comparisons += 1
                    if expected is None or got is None:
                        undefined += 1
                        if (expected is None) != (got is None):
                            failures.append(dict(checkpoint=filename.name, condition=row['condition'], seed=row['seed'], metric=key, reason='undefined calibration mismatch'))
                    else:
                        error = abs(expected - got)
                        max_error = max(max_error, error)
                        if not np.isclose(expected, got, atol=1e-10, rtol=1e-8):
                            failures.append(dict(condition=row['condition'], seed=row['seed'], mode=row['mode'], metric=key, expected=expected, actual=got))
    result = dict(status='passed' if not failures else 'failed', checkpoint_count=len(rows),
        comparisons=comparisons, undefined_comparisons=undefined, max_absolute_error=max_error,
        tolerance=dict(atol=1e-10, rtol=1e-8), failures=failures)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
