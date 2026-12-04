"""Functional, geometry, calibration and complete-cohort diagnostic checks."""
import copy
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
SPEC = importlib.util.spec_from_file_location('mechanism_probes', ROOT/'scripts/scale_mechanism/probes.py')
probes = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(probes)
SPEC_BUILD = importlib.util.spec_from_file_location('mechanism_builder', ROOT/'scripts/scale_mechanism/builder.py')
builder = importlib.util.module_from_spec(SPEC_BUILD); SPEC_BUILD.loader.exec_module(builder)
from revision.models import make_model
from revision.illusions import evaluate_illusions
torch.set_num_threads(2)
GRAY = np.array([.10708526937035828,.10174678019485514,.08126598591845993])


@pytest.mark.parametrize('objective,readout,padding', [
    ('classify','base','zeros'),('regress','base','zeros'),
    ('classify','center_only','replicate'),('regress','center_only','replicate'),
    ('classify','learned_b','zeros'),('regress','learned_b','replicate')])
def test_native_parity_across_objectives_readouts_and_padding(objective, readout, padding):
    config = dict(patch_size=27, dilation=3, seed=60, readout=readout, padding_mode=padding)
    net = make_model(config,60,objective=objective).eval()
    if hasattr(net,'b'):
        with torch.no_grad(): net.b.fill_(-.7)
    native = evaluate_illusions(net,GRAY)
    for axis, vector in probes.AXES.items():
        metrics = probes.probe(net,GRAY,vector)
        result = probes.parity_check(metrics,dict(illusions=native),axis,[objective,readout,padding])
        assert not result['failures']
        assert result['checks']==5
        assert (metrics['output_logits'] is None)==(objective=='regress')


@pytest.mark.parametrize('padding',['zeros','replicate'])
@pytest.mark.parametrize('readout',['base','spatial','learned_b'])
def test_geometry_changes_preserve_all_parameters_and_do_not_modify_source(padding,readout):
    config=dict(patch_size=27,dilation=3,padding_mode=padding,readout=readout,seed=61)
    net=make_model(config,61).eval()
    state={k:v.clone() for k,v in net.state_dict().items()}
    original=torch.randn(3,3,27,27)
    with torch.no_grad(): before=net(original).clone()
    for p,t,d in ((9,3,1),(81,9,5),(45,9,3)):
        alt=probes.altered(net,p,t,d)
        assert alt.conv1.padding_mode==padding
        assert alt.geometry.patch_size==p and alt.geometry.target_size==t
        assert alt.conv1.dilation==(d,d) and alt.conv1.padding==(d,d)
        assert alt.conv1._reversed_padding_repeated_twice==(d,)*4
        for key,value in state.items(): assert torch.equal(alt.state_dict()[key],value)
        x=probes.probe_batch(p,t,GRAY,probes.AXES['BY'])
        with torch.no_grad():
            assert alt.features(x).shape[-2:]==(p,p)
            assert alt(x).shape==(7,2)
    assert net.geometry.patch_size==27 and net.geometry.target_size==9 and net.dilation==3
    with torch.no_grad(): assert torch.equal(net(original),before)


@pytest.mark.parametrize('padding',['zeros','replicate'])
@pytest.mark.parametrize('target,dilation',[(3,1),(9,1),(9,3),(15,5),(3,5)])
def test_boundary_decomposition_and_exact_local_interior_null(padding,target,dilation):
    net=probes.altered(make_model(dict(patch_size=27,seed=60,padding_mode=padding),60),81,target,dilation)
    x=probes.probe_batch(81,target,GRAY,probes.AXES['BY'])
    target_mask,boundary,interior=probes.boundary_masks(net.geometry,dilation)
    with torch.no_grad(): delta=(net.features(x)[5]-net.features(x)[6])/2
    assert torch.equal(delta[:,interior],torch.zeros_like(delta[:,interior]))
    metrics=probes.probe(net,GRAY,probes.AXES['BY'])
    n_boundary,n_target=boundary.sum(),target_mask.sum()
    assert n_boundary==target**2-max(target-2*dilation,0)**2
    target_delta=np.array(metrics['local_target']['raw_delta'])
    edge_delta=np.array(metrics['local_boundary']['raw_delta'])
    np.testing.assert_allclose(target_delta,edge_delta*n_boundary/n_target,atol=1e-8,rtol=1e-5)
    if interior.any():
        assert metrics['local_interior']['raw_delta']==[0.]*4
    else:
        assert metrics['local_interior'] is None


def test_undefined_calibration_is_not_reported_as_zero_induction():
    net=make_model(dict(patch_size=9,seed=62),62)
    with torch.no_grad():
        for param in net.parameters(): param.zero_()
    result=probes.probe(net,GRAY,probes.AXES['BY'])
    for value in result.values():
        assert value['normalized_shift'] is None
        assert value['calibration_squared_norm']==0.
        assert value['raw_delta']==[0.]*len(value['raw_delta'])
        assert value['undefined_reason']=='calibration_squared_norm_not_above_1e-14'
    assert probes.projected([1.,0.],[0.,0.])['raw_shift_l2']==1.
    with pytest.raises(FloatingPointError): probes.projected([np.nan],[1.])


def test_functional_stimuli_have_matched_rms_positive_excitation_and_declared_coverage():
    patterns=list(probes.functional_patterns())
    assert len(patterns)==19
    identities={(row['pattern'],row['orientation_degrees'],row['cycles_per_canvas'],row['phase_degrees']) for row,_ in patterns}
    assert len(identities)==19
    for axis in probes.FUNCTIONAL_AXES.values():
        for metadata,pattern in patterns:
            x,vector=probes.functional_stimuli(GRAY,axis,pattern)
            np.testing.assert_allclose(np.mean(vector**2),1.,atol=1e-14)
            np.testing.assert_allclose(np.mean(pattern**2),1.,atol=1e-14)
            actual=(x[1].numpy()/GRAY[:,None,None])-1
            np.testing.assert_allclose(np.sqrt(np.mean(actual**2)),.15,atol=4e-8)
            assert x.min()>0
            if metadata['pattern']!='uniform': np.testing.assert_allclose(pattern.mean(),0.,atol=1e-14)


def test_functional_pre_relu_responses_obey_affine_linearity():
    net=probes.altered(make_model(dict(patch_size=27,seed=60),60),81,27,1)
    pattern=list(probes.functional_patterns())[4][1]
    x,_=probes.functional_stimuli(GRAY,[1.,-1.,0.],pattern)
    half,_=probes.functional_stimuli(GRAY,[1.,-1.,0.],pattern,amplitude=.075)
    with torch.no_grad():
        z=net.conv1(x).numpy(); z_half=net.conv1(half).numpy()
    np.testing.assert_allclose((z[1]+z[2])/2,z[0],atol=2e-8,rtol=2e-6)
    # The two contrast batches are independently rounded to float32; a few
    # near-zero differences consequently disagree by one output ulp.
    np.testing.assert_allclose((z[1]-z[2])/2,z_half[1]-z_half[2],atol=1e-7,rtol=3e-5)
    rows=list(probes.functional_probe(net,GRAY))
    assert len(rows)==114
    assert {r['axis'] for r in rows}==set(probes.FUNCTIONAL_AXES)
    assert all(len(r['metrics']['conv1_pre_relu']['center_odd_half_difference'])==8 for r in rows)


def descriptors_from_design(design):
    return [dict(source_job_id=f"E1_{row['condition']}_s{seed:02d}",source_condition=row['condition'],
                 condition_family=row['family'],partition=row['partition'],seed=seed,mode=mode,
                 training_patch_size=row['patch_size'],training_dilation=row['dilation'])
            for row in design['conditions'] for seed in row['seeds'] for mode in row['models']]


def test_prospective_matrix_and_diagnostic_counts():
    design=builder.make_design(); descriptors=descriptors_from_design(design)
    assert len(descriptors)==4480
    assert sum(d['condition_family'] in ('core','support') for d in descriptors)==2240
    assert sum(probes.diagnostic_selected(d) for d in descriptors)==120
    for descriptor in descriptors:
        geometries=probes.induction_geometries(descriptor)
        assert len(geometries)==len(set(geometries))
        if descriptor['condition_family']=='support': assert len(geometries)==11
        if probes.diagnostic_selected(descriptor):
            assert len(geometries)==35
            assert sum(g[0]=='fixed_canvas' for g in geometries)==18
            assert sum(g[0]=='outer_extent' for g in geometries)==6
    protocol=json.loads((ROOT/'reproducibility/cohorts/scale_mechanism/protocol.json').read_text())
    result=probes.validate_probe_plan(protocol,descriptors)
    assert result['n_functional_rows']==13680 and result['n_native_rows']==8960
    broken=copy.deepcopy(protocol);broken['probes']['functional']['rms_cone_contrast']=.2
    with pytest.raises(ValueError,match='functional'): probes.validate_probe_plan(broken,descriptors)


def test_complete_manifest_rejects_omitted_jobs_and_changed_parameters(tmp_path):
    design=builder.make_design()
    jobs=[]; configs=tmp_path/'configs';configs.mkdir()
    for row in design['conditions']:
        for seed in row['seeds']:
            cfg=builder.configuration(row,seed,{})
            path=configs/(cfg['id']+'.json');path.write_text(json.dumps(cfg))
            jobs.append(dict(id=cfg['id'],command=['python','worker','--config',str(path)]))
    manifest=tmp_path/'manifest.json';manifest.write_text(json.dumps(jobs))
    assert len(probes.manifest_models(tmp_path,design))==4480
    manifest.write_text(json.dumps(jobs[:-1]))
    with pytest.raises(ValueError,match='complete prospective'): probes.manifest_models(tmp_path,design)
    manifest.write_text(json.dumps(jobs))
    path=Path(jobs[-1]['command'][-1]);cfg=json.loads(path.read_text());cfg['epochs']=80;path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError,match='epochs'): probes.manifest_models(tmp_path,design)


def test_completion_audit_status_and_post_audit_tampering(tmp_path):
    protocol=tmp_path/'protocol.json'; protocol.write_text('{}')
    job=tmp_path/'jobs'/'one_job'; job.mkdir(parents=True)
    cp=job/'classify.pt'; rp=cp.with_suffix('.json')
    cp.write_bytes(b'checkpoint'); rp.write_text('{}')
    descriptor=dict(source_job_id='one_job',mode='classify')
    audit=dict(status='passed',protocol_sha256=probes.sha(protocol),model_json_records=1,
               model_checkpoints=1,completed_jobs=1,
               source_files_sha256={str(p):probes.sha(p) for p in (cp,rp)})
    (tmp_path/'completion_audit.json').write_text(json.dumps(audit))
    assert probes.verify_completion(tmp_path,protocol,[descriptor])['status']=='passed'
    cp.write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError,match='changed since'): probes.verify_completion(tmp_path,protocol,[descriptor])
    cp.write_bytes(b'checkpoint');audit['model_checkpoints']=0
    (tmp_path/'completion_audit.json').write_text(json.dumps(audit))
    with pytest.raises(ValueError,match='complete-cohort'): probes.verify_completion(tmp_path,protocol,[descriptor])


@pytest.mark.parametrize('mode,condition,seed',[('classify','p9_baseline',0),('regress','p27_fixed',1)])
def test_published_checkpoint_native_parity(mode,condition,seed):
    source=os.environ.get('COLOR_REFERENCE_RUN')
    if not source: pytest.skip('Set COLOR_REFERENCE_RUN for saved historical-checkpoint parity.')
    cp=Path(source)/'jobs'/f'E1_{condition}_s{seed:02d}'/f'{mode}.pt'
    checkpoint=torch.load(cp,map_location='cpu',weights_only=True)
    native=json.loads(cp.with_suffix('.json').read_text())
    net=make_model(checkpoint['config'],seed,objective='regress' if mode=='regress' else 'classify')
    net.load_state_dict(checkpoint['state_dict'],strict=True)
    for axis,vector in probes.AXES.items():
        result=probes.parity_check(probes.probe(net,native['cardinal_axes_reference_lms'],vector),native,axis,str(cp))
        assert not result['failures']
