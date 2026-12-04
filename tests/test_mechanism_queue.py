"""Exact mechanism matrix, data provenance, and complete-cohort failure guards."""
from datetime import datetime,timedelta,timezone
from importlib.metadata import version
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import sys
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=ROOT/'scripts/scale_mechanism'
sys.path.insert(0,str(SCRIPTS))
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj
builder=module('mechanism_builder',SCRIPTS/'builder.py')
audit=module('mechanism_audit',SCRIPTS/'audit.py')
queue=module('mechanism_queue',SCRIPTS/'queue_runner.py')


def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj))


@pytest.fixture
def inputs(tmp_path,monkeypatch):
    # Generic script import names must refer to this study, even when tests for
    # the preserved expansion helpers have already been collected.
    monkeypatch.setitem(sys.modules,'builder',builder)
    monkeypatch.setitem(sys.modules,'queue_runner',queue)
    runtime=tmp_path/'runtime';run=tmp_path/'run'
    shutil.copytree(ROOT/'revision',runtime/'revision')
    shutil.copytree(SCRIPTS,runtime/'scripts/scale_mechanism')
    (runtime/'scripts/imported_helper').mkdir()
    (runtime/'scripts/imported_helper/helper.py').write_text('VALUE=1\n')
    (runtime/'reproducibility/scale_mechanism').mkdir(parents=True)
    put(runtime/'reproducibility/scale_mechanism/analysis_plan.json',{'fixed':'before outcomes'})
    source,pilot,confirmation,expansion=[tmp_path/n for n in ('original','pilot','confirmation','expansion')]
    roots=[source,pilot,confirmation,expansion]
    template=dict(id='E1_p27_fixed_s00',stage='E1',condition='p27_fixed',seed=0,patch_size=27,dilation=1,
                  noise='iid',n_train=4000,n_validation=800,n_test=1000,epochs=80,batch_size=128,
                  probes=True,decode=True,training_device='mps')
    put(source/'configs/E1_p27_fixed_s00.json',template)
    put(source/'nulls/k8-b4.json',{'threshold':.5,'legacy_threshold':.6,'scores':[.1,.2]})
    for root,seed in zip(roots[1:],(9,49,59)):put(root/'configs/prior.json',dict(template,seed=seed))
    environment=dict(python=platform.python_version(),torch=version('torch'),numpy=version('numpy'),platform=platform.platform())
    put(source/'jobs/E1_p27_fixed_s00/provenance.json',environment)
    partitions={};prepared={}
    original_data=tmp_path/'original_data'
    for i,(partition,splits) in enumerate(builder.PARTITIONS.items()):
        destination=original_data if partition=='S0' else expansion/'data'/partition
        directory=destination/'prepared';directory.mkdir(parents=True)
        for scene in range(1,9):
            target=original_data/'prepared'/f'scene{scene}.npy'
            if partition=='S0':np.save(target,np.ones((2,2,31),dtype=np.float32)*(.1+.01*scene))
            else:(directory/target.name).symlink_to(target)
        for split in ('train','validation','test'):
            np.save(directory/f'{split}_bank.npy',np.full((16,31),.2+.01*i,dtype=np.float32))
        put(directory/'manifest.json',dict(source='SYNTHETIC_TEST_FIXTURE_ONLY',splits={k:[f'scene{n}' for n in v] for k,v in splits.items()}))
        paths=list(directory.glob('*'))
        prepared[partition]=dict(data_dir=str(destination),splits=splits,prepared_files_sha256={str(p):builder.sha256(p) for p in paths})
        partitions[partition]=dict(splits,data_dir=str(destination))
    preparation=expansion/'partition_preparation.json';put(preparation,dict(status='prepared',partitions=prepared))
    design=builder.make_design()
    protocol=dict(design,frozen_at_utc=(datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat(),
        training=dict(design['training'],template_config_sha256=builder.sha256(source/'configs/E1_p27_fixed_s00.json')),
        partitions=partitions,inputs=dict(zip(('source_run','pilot_run','confirmation_run','expansion_run'),map(str,roots))),
        scientific_source_sha256={str(p.relative_to(runtime)):builder.sha256(p) for p in sorted((runtime/'revision').rglob('*.py'))})
    protocol['inputs']['partition_preparation_sha256']=builder.sha256(preparation)
    protocol['inputs']['original_null_sha256']=builder.sha256(source/'nulls/k8-b4.json')
    path=run/'protocol.json';put(path,protocol)
    return dict(runtime=runtime,run=run,protocol=path),roots


def test_exact_matrix_and_factorial_reuse():
    design=builder.make_design();counts=design['counts']
    assert counts['jobs']==1180 and counts['records']==4480
    assert counts['trained_models']==3420 and counts['initialization_controls']==1060
    assert counts['jobs_by_family']==dict(core=400,support=160,factorial=240,readout=200,neutral=60,extended_training=120)
    assert len(design['conditions'])==90 and len(design['factorial_cells'])==32
    arms={a['condition']:a for a in design['conditions']}
    cells={(c['partition'],c['patch_size'],c['dilation'],c['padding_mode'],c['noise']) for c in design['factorial_cells']}
    assert len(cells)==32
    assert sum(len(c['seeds']) for c in design['factorial_cells'] if c['reuses_core_or_support'])==80
    for cell in design['factorial_cells']:
        assert cell['condition'] in arms
        assert all(cell[k]==arms[cell['condition']][k] for k in ('partition','patch_size','dilation','padding_mode','noise'))
    assert all(a['models']==['classify','regress'] and a['epochs']==320 for a in arms.values() if a['family']=='extended_training')


def test_builder_routes_dependencies_freezes_helpers_and_preserves_inputs(inputs):
    args,roots=inputs;before={str(p):builder.sha256(p) for p in (roots[3]/'data').rglob('*') if p.is_file()}
    frozen=builder.build(**args,python='/venv/bin/python')
    assert frozen['jobs']==1180 and frozen['records']==4480
    jobs=json.loads((args['run']/'manifest.json').read_text());core={j['id'] for j in jobs[:560]}
    assert len(core)==560 and all(j['metadata']['family'] in ('core','support') for j in jobs[:560])
    assert all(j['metadata']['seed']==60 for j in jobs[:28])
    assert all(not j['depends_on'] for j in jobs[:560])
    assert all(set(j['depends_on'])==core for j in jobs[560:])
    for job in jobs:
        command=job['command'];meta=job['metadata'];cfg=json.loads(Path(command[command.index('--config')+1]).read_text())
        assert command[0]=='/venv/bin/python'
        assert command[command.index('--data-dir')+1]==frozen['partition_data_dirs'][meta['partition']]
        assert 'partition' not in cfg and 'family' not in cfg and cfg['models']==meta['models']
    assert all(builder.sha256(p)==value for p,value in before.items())
    helper=args['runtime']/'scripts/imported_helper/helper.py'
    assert str(helper) in frozen['files']
    assert str(args['runtime']/'reproducibility/scale_mechanism/analysis_plan.json') in frozen['files']
    queue.verify_freeze(args['run'],args['runtime'])
    helper.write_text('VALUE=2\n')
    with pytest.raises(ValueError,match='changed'):queue.verify_freeze(args['run'],args['runtime'])
    with pytest.raises(FileExistsError):builder.build(**args)


@pytest.mark.parametrize('index',range(4))
def test_fresh_seed_overlap_in_all_historical_cohorts(inputs,index):
    args,roots=inputs;put(roots[index]/'configs/collision.json',{'seed':60})
    with pytest.raises(ValueError,match='already used'):builder.build(**args)
    assert not (args['run']/'configs').exists()


def test_protocol_or_partition_tampering_fails_before_configs(inputs):
    args,roots=inputs;p=json.loads(args['protocol'].read_text());p['conditions'][0]['patch_size']=15
    put(args['protocol'],p)
    with pytest.raises(ValueError,match='matrix'):builder.build(**args)
    assert not (args['run']/'configs').exists()
    p['conditions']=builder.make_design()['conditions'];put(args['protocol'],p)
    bank=roots[3]/'data/S2/prepared/test_bank.npy'
    with bank.open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='data changed'):builder.build(**args)
    assert not (args['run']/'configs').exists()


def test_original_null_calibration_is_frozen(inputs):
    args,roots=inputs;path=roots[0]/'nulls/k8-b4.json'
    original=path.read_text();put(path,{'threshold':.9,'legacy_threshold':.6,'scores':[.1,.2]})
    with pytest.raises(ValueError,match='null calibration'):builder.build(**args)
    assert not (args['run']/'configs').exists()
    path.write_text(original)
    frozen=builder.build(**args)
    assert frozen['files'][str(path)]==builder.sha256(path)
    put(path,{'threshold':.9,'legacy_threshold':.6,'scores':[.1,.2]})
    with pytest.raises(ValueError,match='changed'):queue.verify_freeze(args['run'],args['runtime'])


def test_epoch_mode_and_tensor_guards():
    cfg=dict(seed=60,epochs=320,models=['classify','regress']);null=dict(threshold=.5,legacy_threshold=.6)
    row=dict(config=cfg,mode='regress',seed=60,training_device='mps',analysis_device='cpu',precision='float32',
             learning_curve=[dict(epoch=i,loss=.1) for i in range(1,321)],
             metrics=dict(null_threshold=.5,legacy=dict(threshold=.6),n_filters=8))
    audit.check_record(row,cfg,'regress',null)
    row['learning_curve'].pop()
    with pytest.raises(ValueError,match='incomplete'):audit.check_record(row,cfg,'regress',null)
    done=dict(status='complete',config_sha256=audit.config_digest(cfg),models=['classify','regress'])
    audit.check_done(done,cfg);done['models']=builder.MODES
    with pytest.raises(ValueError,match='mode list'):audit.check_done(done,cfg)
    state={'weight':torch.ones(1)}
    with pytest.raises(ValueError,match='Invalid final tensor'):
        audit.check_checkpoint(dict(config=cfg,mode='regress',initial_state_dict=state,
                                    state_dict={'weight':torch.tensor([float('nan')])}),cfg,'regress',state,torch)


def test_full_cohort_audit_and_readout_pairing(inputs):
    args,roots=inputs;frozen=builder.build(**args)
    null={'threshold':.5,'legacy_threshold':.6,'scores':[.1,.2]}
    put(roots[0]/'nulls/k8-b4.json',null);put(args['run']/'nulls/k8-b4.json',null)
    from revision.data import Bank
    from revision.models import make_model
    banks={key:Bank(path) for key,path in frozen['partition_data_dirs'].items()}
    arms={a['condition']:a for a in builder.make_design()['conditions']};initial={}
    protocol=json.loads(args['protocol'].read_text())
    for path in (args['run']/'configs').glob('*.json'):
        cfg=json.loads(path.read_text());arm=arms[cfg['condition']];partition=arm['partition'];job=args['run']/'jobs'/cfg['id']
        put(job/'config.json',cfg);put(job/'trial_metadata.json',dict(seed=cfg['seed'],partition=partition))
        put(job/'provenance.json',dict(config_sha256=audit.config_digest(cfg),source_sha256=protocol['scientific_source_sha256'],
            device='mps',analysis_device='cpu',precision='float32',torch_threads=2,data=banks[partition].manifest,**frozen['environment']))
        put(job/'done.json',dict(status='complete',config_sha256=audit.config_digest(cfg),models=cfg['models']))
        for mode in cfg['models']:
            key=(cfg['seed'],mode,arm['readout'])
            if key not in initial:initial[key]=make_model(cfg,cfg['seed'],'regress' if mode=='regress' else 'classify').state_dict()
            row=dict(config=cfg,mode=mode,seed=cfg['seed'],training_device='cpu_initialization' if mode=='untrained' else 'mps',
                analysis_device='cpu',precision='float32',learning_curve=[] if mode=='untrained' else [dict(epoch=i,loss=.2) for i in range(1,cfg['epochs']+1)],
                metrics=dict(null_threshold=.5,legacy=dict(threshold=.6),n_filters=8),cardinal_axes_reference_lms=banks[partition].gray().tolist())
            put(job/f'{mode}.json',row)
            torch.save(dict(config=cfg,mode=mode,initial_state_dict=initial[key],state_dict=initial[key]),job/f'{mode}.pt')
    result=audit.audit(args['run'],args['runtime'])
    assert result['completed_jobs']==1180 and result['model_checkpoints']==4480
    assert result['deterministically_regenerated_initializations']==160 and result['matched_convolutional_bodies']==20
    assert len(result['per_model'])==4480
    assert str(args['run']/'jobs/E1_S0_p9_d1_epochs320_s60/regress.json') in result['source_files_sha256']
    target=args['run']/'jobs/E1_S0_p9_d1_readout_center_only_s60/trial_metadata.json'
    put(target,{'wrong':'pairing'})
    with pytest.raises(ValueError,match='within partition'):
        audit.audit(args['run'],args['runtime'],args['run']/'tampered.json')
    assert not (args['run']/'tampered.json').exists()


def test_portable_cpu_replication_changes_only_backend(inputs):
    args, _ = inputs
    protocol = json.loads(args['protocol'].read_text())
    protocol['training']['training_device'] = 'cpu'
    protocol['replication'] = {'allow_new_environment': True}
    put(args['protocol'], protocol)
    frozen = builder.build(**args, python='/venv/bin/python')
    assert frozen['training_backend'] == 'cpu'
    assert frozen['jobs'] == 1180 and frozen['records'] == 4480
    assert all(json.loads(path.read_text())['training_device'] == 'cpu'
               for path in (args['run'] / 'configs').glob('*.json'))
    assert queue.worker_environment(2, 'cpu')['FORCE_CPU'] == '1'
    assert queue.worker_environment(2, 'mps')['FORCE_CPU'] == '0'
    cpu, mps = builder.make_design('cpu'), builder.make_design('mps')
    cpu['training']['training_device'] = 'mps'
    assert cpu == mps
