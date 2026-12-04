"""Meaningful numerical and completeness checks for the fresh-seed probe runner."""
import ast
import copy
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location('expansion_frozen_probes', ROOT/'scripts/scale_expansion/frozen_sweep.py')
sweep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sweep)
from revision.models import make_model
from revision.illusions import AXES, evaluate_illusions
sweep.make_model = make_model
sweep.gray = np.array([.3, .25, .15])
torch.set_num_threads(2)


def published_probe_namespace():
    path = ROOT/'reproducibility/scale_diagnostics/run_scale_diagnostics.py'
    nodes = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
             and n.name in ('probe_batch', 'projected', 'probe')]
    namespace = dict(np=np, torch=torch, gray=sweep.gray, amp=.15)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def assert_nested_close(actual, expected, atol=1e-6, rtol=1e-5):
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key in expected:
            assert_nested_close(actual[key], expected[key], atol, rtol)
    elif expected is None:
        assert actual is None
    else:
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def compare_production(net):
    native = evaluate_illusions(net, sweep.gray)
    for axis in sweep.AXIS_NAMES:
        row = sweep.probe(net, AXES[axis])
        source = native['axes'][axis]
        minus, plus = source['simultaneous']
        for scope, field in (('local_target', 'local_target_shift'),
                             ('global_representation', 'readout_shift'),
                             ('local_interior', 'local_interior_shift')):
            a, b = minus[field], plus[field]
            expected = (b-a)/2 if a is not None and b is not None else None
            actual = row[scope]['normalized_shift'] if row[scope] is not None else None
            assert_nested_close(actual, expected)
        for scope, field in (('local_target', 'calibration_local_norm'),
                             ('global_representation', 'calibration_readout_norm')):
            assert_nested_close(row[scope]['calibration_squared_norm'], source[field]**2)
    return native


def test_published_stimulus_and_projection_are_verbatim():
    sweep.check_probe_parity(ROOT/'reproducibility/scale_diagnostics/run_scale_diagnostics.py')
    namespace = published_probe_namespace()
    for p, _ in sweep.GEOMETRIES:
        for axis in AXES.values():
            np.testing.assert_array_equal(sweep.probe_batch(p, axis), namespace['probe_batch'](p, axis))
    assert sweep.projected([1, 2], [0, 0])['normalized_shift'] is None
    assert sweep.projected([1, 2], [0, 0])['calibration_squared_norm'] == 0


@pytest.mark.parametrize('objective', ['classify', 'regress'])
@pytest.mark.parametrize('size,dilation', [(15,1),(27,3),(45,5)])
def test_generic_probe_matches_production_and_preserves_objective(objective,size,dilation):
    config = dict(patch_size=size, dilation=dilation, seed=41)
    net = make_model(config, config['seed'], objective=objective).eval()
    compare_production(net)
    namespace = published_probe_namespace()
    for p, d in ((9, 1), (27, 1), (27, 3), (45, 5)):
        alt = sweep.altered(net, config, p, d)
        assert alt.objective == objective
        assert alt.head[-1].out_features == (1 if objective == 'regress' else 2)
        for name, value in net.state_dict().items():
            assert torch.equal(value, alt.state_dict()[name])
        with torch.no_grad():
            prior = namespace['probe'](alt, AXES['BY'])
            current = sweep.probe(alt, AXES['BY'])
        if objective == 'regress':
            prior['output_logits'] = None
        assert_nested_close(current, prior, atol=0, rtol=0)


def test_dead_calibrations_remain_null_and_shape_empty_interior_is_null():
    config = dict(patch_size=9, seed=30)
    net = make_model(config, 30)
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
    for p, d in ((9, 1), (27, 3)):
        row = sweep.probe(sweep.altered(net, config, p, d), AXES['BY'])
        for scope in sweep.SCOPES:
            assert row[scope]['normalized_shift'] is None
            assert row[scope]['calibration_squared_norm'] == 0
            assert row[scope]['raw_signed_projection'] == 0
    # Interior can be geometrically absent independently of a dead calibration.
    row = sweep.probe(sweep.altered(net, config, 9, 3), AXES['BY'])
    assert row['local_interior'] is None


def test_joint_valid_denominators_do_not_mix_seed_cohorts():
    values = {str(t): {s: float(t+s) for s in sweep.SEEDS} for t in sweep.TRAINING_SIZES}
    values['9'][51] = None
    values['45'][59] = None
    curve = sweep.joint_valid_curve(values)
    assert curve['n_joint_valid'] == 8
    assert curve['undefined_seeds'] == [51, 59]
    assert all(v['n_valid'] == 8 and v['n_undefined'] == 2 for v in curve['means'].values())
    assert curve['per_seed']['9'][1]['value'] is None
    del values['15'][50]
    with pytest.raises(ValueError, match='Every size'):
        sweep.joint_valid_curve(values)


def synthetic_sweep_rows():
    return [dict(source_condition=c, split=g['split'], training_patch_size=g['patch_size'],
                 training_dilation=g['dilation'], seed=s, mode=m, patch_size=p, dilation=d, axis=a,
                 probe_gray_kind='common_original_training_gray', probe_gray_lms=[.3,.25,.15])
            for c,g in sweep.expected_conditions().items() for s in sweep.SEEDS for m in sweep.MODES
            for p,d in sweep.GEOMETRIES for a in sweep.AXIS_NAMES]


def test_complete_row_matrix_rejects_partial_duplicate_or_mixed_gray_cohorts():
    rows = synthetic_sweep_rows()
    assert len(sweep.index_rows(rows)) == 13200
    with pytest.raises(ValueError, match='13200'):
        sweep.index_rows(rows[:-1])
    with pytest.raises(ValueError, match='13200'):
        sweep.index_rows(rows[:-1]+[rows[0]])
    rows[-1]['probe_gray_lms'] = [.4,.25,.15]
    with pytest.raises(ValueError, match='mixes reference gray'):
        sweep.index_rows(rows)
    rows[-1]['probe_gray_lms'] = [.3,.25,.15]
    rows[-1]['probe_gray_kind'] = 'native_training_gray'
    with pytest.raises(ValueError, match='same reference gray'):
        sweep.index_rows(rows)


@pytest.mark.parametrize('mode,condition,seed', [('classify', 'p9_baseline', 0),
                                               ('classify', 'p27_fixed', 1),
                                               ('regress', 'p27_fixed', 1)])
def test_saved_published_checkpoint_native_parity(mode, condition, seed):
    source = os.environ.get('COLOR_REFERENCE_RUN')
    data = os.environ.get('COLOR_DATA_DIR')
    if not source or not data:
        pytest.skip('Set COLOR_REFERENCE_RUN and COLOR_DATA_DIR to audit saved published checkpoints.')
    from revision.data import Bank
    old_gray = sweep.gray
    try:
        sweep.gray = Bank(Path(data), synthetic=False).gray()
        checkpoint = torch.load(Path(source)/'jobs'/f'E1_{condition}_s{seed:02d}'/f'{mode}.pt',
                                map_location='cpu', weights_only=True)
        net = make_model(checkpoint['config'], seed, objective='regress' if mode == 'regress' else 'classify')
        net.load_state_dict(checkpoint['state_dict'], strict=True)
        compare_production(net)
        if mode == 'classify':
            prior = published_probe_namespace()
            with torch.no_grad():
                assert_nested_close(sweep.probe(net, AXES['BY']), prior['probe'](net, AXES['BY']), atol=0, rtol=0)
    finally:
        sweep.gray = old_gray


def test_frozen_protocol_and_seed_exclusion():
    path = ROOT/'reproducibility/cohorts/scale_expansion/protocol.json'
    if not path.exists():
        pytest.skip('No local frozen expansion protocol.')
    protocol = json.loads(path.read_text())
    sweep.validate_protocol(protocol, datetime.now(timezone.utc))
    for block, key, value in [('training', 'seeds', list(range(20))),
                              ('frozen_sweep', 'models', ['classify']),
                              ('frozen_sweep', 'contrast_amplitude', .2)]:
        broken = copy.deepcopy(protocol)
        broken[block][key] = value
        with pytest.raises(ValueError):
            sweep.validate_protocol(broken, datetime.now(timezone.utc))


def test_completion_audit_rejects_changed_artifacts_and_missing_models(tmp_path):
    protocol = tmp_path/'protocol.json'
    protocol.write_text('{}')
    checksums = {}
    for condition in sweep.expected_conditions():
        for seed in sweep.SEEDS:
            job = tmp_path/'jobs'/f'E1_{condition}_s{seed:02d}'
            job.mkdir(parents=True)
            for mode in sweep.MODES:
                for suffix in ('.pt', '.json'):
                    artifact = job/(mode+suffix)
                    artifact.write_text('audited artifact')
                    checksums[str(artifact)] = sweep.sha(artifact)
    record = dict(status='passed', completed_jobs=150, model_json_records=600, model_checkpoints=600,
                  protocol_sha256=sweep.sha(protocol), source_files_sha256=checksums)
    audit = tmp_path/'completion_audit.json'
    audit.write_text(json.dumps(record))
    assert sweep.verify_completion_audit(tmp_path, protocol)['checkpoints_verified'] == 600
    checkpoint = tmp_path/'jobs/E1_S0_p9_d1_s50/classify.pt'
    checkpoint.write_text('changed after audit')
    with pytest.raises(ValueError, match='changed since'):
        sweep.verify_completion_audit(tmp_path, protocol)
    checkpoint.write_text('audited artifact')
    record['source_files_sha256'].pop(str(checkpoint))
    audit.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='all 600'):
        sweep.verify_completion_audit(tmp_path, protocol)


def test_native_gray_parity_is_separate_and_requires_all_600_networks():
    rows, native = [], {}
    for condition, descriptor in sweep.expected_conditions().items():
        gray = [.3+int(descriptor['split'][1])*.05,.25,.15]
        for seed in sweep.SEEDS:
            for mode in sweep.MODES:
                identity = (condition,seed,mode)
                axes = {}
                for axis in sweep.AXIS_NAMES:
                    pair = [dict(surround_contrast=sign*.15,local_target_shift=sign*.1,
                                 readout_shift=sign*.2,local_interior_shift=0.) for sign in (-1,1)]
                    axes[axis] = dict(simultaneous=pair,calibration_local_norm=2.,calibration_readout_norm=3.)
                    metrics = dict(local_target=dict(normalized_shift=.1,calibration_squared_norm=4.),
                                   global_representation=dict(normalized_shift=.2,calibration_squared_norm=9.),
                                   local_interior=dict(normalized_shift=0.,calibration_squared_norm=4.),
                                   output_logits=None)
                    rows.append(dict(source_condition=condition,seed=seed,mode=mode,axis=axis,
                                     patch_size=descriptor['patch_size'],dilation=descriptor['dilation'],
                                     probe_gray_kind='native_training_gray',probe_gray_lms=gray,metrics=metrics))
                native[identity] = dict(cardinal_axes_reference_lms=gray,illusions=dict(axes=axes))
    result = sweep.compare_native(rows,native)
    assert result['passed'] and result['native_axis_rows']==1200 and result['checks']==6000
    with pytest.raises(ValueError,match='1200'):
        sweep.compare_native(rows[:-1],native)
    rows[-1]['probe_gray_kind']='common_original_training_gray'
    with pytest.raises(ValueError,match='own training gray'):
        sweep.compare_native(rows,native)
    rows[-1]['probe_gray_kind']='native_training_gray'
    rows[-1]['probe_gray_lms']=[.9,.9,.9]
    with pytest.raises(ValueError,match='different gray'):
        sweep.compare_native(rows,native)


def test_data_manifest_has_exact_split_assignments(tmp_path):
    jobs=[]
    for condition,desc in sweep.expected_conditions().items():
        for seed in sweep.SEEDS:
            jobs.append(dict(id=f'E1_{condition}_s{seed:02d}',command=['python','worker.py','--data-dir',str(tmp_path/desc['split'])]))
    path=tmp_path/'manifest.json';path.write_text(json.dumps(jobs))
    assert sweep.partition_data_from_manifest(tmp_path)=={s:tmp_path/s for s in sweep.SPLITS}
    jobs[-1]['command'][-1]=str(tmp_path/'unexpected_data')
    path.write_text(json.dumps(jobs))
    with pytest.raises(ValueError,match='different data roots'):
        sweep.partition_data_from_manifest(tmp_path)
