"""Reproduce every mechanistic-study regressor's test metrics without changing predictions."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '2'
os.environ.update(DEVICE='cpu', FORCE_CPU='1', PYTHONDONTWRITEBYTECODE='1')
sys.dont_write_bytecode = True


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('run', 'runtime', 'output'):
        parser.add_argument('--' + key, required=True, type=Path)
    args = parser.parse_args()
    run, runtime, output = args.run.resolve(), args.runtime.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError('Preserve the existing prediction audit.')
    sys.path.insert(0, str(runtime))
    sys.path.insert(0, str(runtime / 'scripts' / 'scale_mechanism'))
    import numpy as np
    import torch
    from queue_runner import verify_freeze
    from revision.data import Bank
    from revision.models import make_model
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)
    freeze = verify_freeze(run, runtime)
    audit_path = run / 'completion_audit.json'
    audit = json.loads(audit_path.read_text())
    if (audit.get('status') != 'passed' or audit.get('completed_jobs') != 1180
            or audit.get('model_json_records') != 4480 or audit.get('model_checkpoints') != 4480
            or audit.get('protocol_sha256') != sha256(run / 'protocol.json')):
        raise ValueError('A complete integrity audit is required first.')
    manifest = json.loads((run / 'manifest.json').read_text())
    design = json.loads((run / 'protocol.json').read_text())
    conditions = {r['condition']: r for r in design['conditions']}
    expected = {f'E1_{c}_s{s:02d}' for c, arm in conditions.items() for s in arm['seeds']}
    if len(manifest) != 1180 or {j['id'] for j in manifest} != expected:
        raise ValueError('Prediction audit requires all 1180 planned configurations.')
    hashes = {str(p): sha256(p) for p in [Path(__file__), audit_path,
              run / 'protocol.json', run / 'freeze.json', run / 'manifest.json']}
    banks, rows, predictions = {}, [], []
    for job in manifest:
        folder = run / 'jobs' / job['id']
        paths = [folder / name for name in ('config.json', 'regress.json', 'regress.pt', 'trial_metadata.json')]
        for path in paths:
            checksum = sha256(path)
            if audit['source_files_sha256'].get(str(path)) != checksum:
                raise ValueError(f'Artifact differs from completion audit: {path}')
            hashes[str(path)] = checksum
        config = json.loads(paths[0].read_text())
        result = json.loads(paths[1].read_text())
        checkpoint = torch.load(paths[2], map_location='cpu', weights_only=True)
        if result['config'] != config or checkpoint['config'] != config or checkpoint['mode'] != 'regress':
            raise ValueError('Checkpoint identity mismatch')
        condition = conditions[config['condition']]
        partition = condition['partition']
        data_dir = job['command'][job['command'].index('--data-dir') + 1]
        if Path(data_dir).resolve() != Path(design['partitions'][partition]['data_dir']).resolve():
            raise ValueError('Partition data path mismatch')
        if partition not in banks:
            banks[partition] = Bank(data_dir, synthetic=False)
        X, labels, truth, metadata = banks[partition].trials('test', config['seed'], config['n_test'], config)
        plain_metadata = json.loads(json.dumps(metadata, default=lambda value: value.tolist()))
        if plain_metadata != json.loads(paths[3].read_text())['test']:
            raise ValueError('Deterministically regenerated test metadata differs')
        net = make_model(config, config['seed'], objective='regress')
        net.load_state_dict(checkpoint['state_dict'], strict=True)
        net.eval()
        raw = torch.cat([net(torch.as_tensor(X[i:i+128], dtype=torch.float32))
                         for i in range(0, len(X), 128)]).numpy()[:, 0]
        pred = raw * 7000. + 14000.
        if not (np.isfinite(X).all() and np.isfinite(truth).all() and np.isfinite(pred).all()):
            raise ValueError('Nonfinite prediction audit input or output')
        squared = (pred.astype(np.float64) - truth.astype(np.float64)) ** 2
        sse = float(squared.sum())
        sst = float(((truth - truth.mean()) ** 2).sum())
        metrics = dict(r2=1. - sse / sst, rmse_kelvin=float(np.sqrt(sse / len(truth))))
        recorded = result['performance']['test']
        if not all(np.isclose(metrics[k], recorded[k], rtol=1e-10, atol=1e-10) for k in metrics):
            raise ValueError(f'Independent prediction metrics disagree for {job["id"]}')
        quantiles = {str(q): float(np.quantile(pred, q)) for q in (0, .01, .25, .5, .75, .99, 1)}
        rows.append(dict(job=job['id'], condition=config['condition'], partition=partition, family=condition['family'],
                         seed=config['seed'], patch_size=config['patch_size'], dilation=config['dilation'],
                         n_test=len(truth), recorded_metrics=recorded, independent_metrics=metrics,
                         absolute_metric_differences={k: abs(metrics[k]-recorded[k]) for k in metrics},
                         prediction_quantiles_kelvin=quantiles,
                         predictions_below_zero=int((pred < 0).sum()),
                         predictions_below_3000=int((pred < 3000).sum()),
                         predictions_above_25000=int((pred > 25000).sum()),
                         sse=sse, sst=sst, all_finite=True))
        predictions.append(dict(job=job['id'], truth_kelvin=truth.tolist(), prediction_kelvin=pred.tolist()))
        del X, net
    verify_freeze(run, runtime)
    output.parent.mkdir(parents=True, exist_ok=True)
    prediction_path = output.with_name('regression_test_predictions.json')
    with prediction_path.open('x') as stream:
        json.dump(predictions, stream, allow_nan=False)
        stream.write('\n')
    report = dict(status='passed', completed_at_utc=datetime.now(timezone.utc).isoformat(),
                  protocol_sha256=sha256(run / 'protocol.json'),
                  model_count=len(rows), regenerated_test_trials=sum(r['n_test'] for r in rows),
                  training=False, predictions_modified=False, rows=rows,
                  source_files_sha256=hashes, per_trial_predictions=str(prediction_path),
                  per_trial_predictions_sha256=sha256(prediction_path),
                  interpretation='All 1180 regressors retained. Unconstrained Kelvin predictions are reproduced without clipping. '
                  'Negative and out-of-range predictions are diagnostics, not exclusion criteria.')
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(dict(status=report['status'], models=len(rows), test_trials=report['regenerated_test_trials'])))


if __name__ == '__main__':
    main()
