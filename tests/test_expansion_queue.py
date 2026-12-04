"""Source-sample conservation, condition/data routing, and complete-cohort guards."""
from datetime import datetime,timedelta,timezone
from importlib.metadata import version
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import numpy as np
import pytest
import torch

ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=ROOT/'scripts'/'scale_expansion'
sys.path.insert(0,str(SCRIPTS))
import prepare_partitions as preparation
import builder
import queue_runner
_spec=importlib.util.spec_from_file_location('expansion_completion_audit',SCRIPTS/'audit.py')
audit=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(audit)


def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj))


@pytest.fixture
def inputs(tmp_path):
    runtime,run,data=[tmp_path/name for name in ('runtime','run','data')]
    source,pilot,confirmation=[tmp_path/name for name in ('source','pilot','confirmation')]
    shutil.copytree(ROOT/'revision',runtime/'revision')
    template=dict(id='E1_p27_fixed_s00',stage='E1',condition='p27_fixed',seed=0,patch_size=27,dilation=1,
                  noise='iid',n_train=4000,n_validation=800,n_test=1000,epochs=80,batch_size=128,
                  probes=True,decode=True,training_device='mps')
    template_path=source/'configs'/'E1_p27_fixed_s00.json';put(template_path,template)
    put(pilot/'configs'/'prior.json',dict(template,seed=9));put(confirmation/'configs'/'prior.json',dict(template,seed=49))
    environment=dict(python=platform.python_version(),torch=version('torch'),numpy=version('numpy'),platform=platform.platform())
    put(source/'jobs/E1_p27_fixed_s00/provenance.json',environment)
    prepared=data/'prepared';prepared.mkdir(parents=True)
    scenes=[];blocks={}
    for scene in range(1,9):
        cube=np.random.default_rng(scene).uniform(.1,.9,(100,101,31)).astype(np.float32)
        path=prepared/f'scene{scene}.npy';np.save(path,cube)
        selection=np.random.default_rng(20261119+scene).choice(10100,10000,replace=False)
        blocks[scene]=cube.reshape(-1,31)[selection]
        scenes.append({'scene':f'scene{scene}','prepared_sha256':builder.sha256(path)})
    for split,scene_ids in preparation.PARTITIONS['S0'].items():
        np.save(prepared/f'{split}_bank.npy',np.concatenate([blocks[s] for s in scene_ids]))
    put(prepared/'manifest.json',dict(schema_version=2,source='SYNTHETIC_TEST_FIXTURE_ONLY',scenes=scenes,
        splits={k:[f'scene{s}' for s in v] for k,v in preparation.PARTITIONS['S0'].items()}))
    design=dict(study='scale_scene_support_expansion',frozen_at_utc=(datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat(),
        training=dict(seeds=list(range(50,60)),models=builder.MODES,noise='iid',n_train=4000,n_validation=800,n_test=1000,
            epochs=80,batch_size=128,training_device='mps',precision='float32',probes=True,decode=True,
            template_config_sha256=builder.sha256(template_path)),
        partitions={k:dict(v,data_dir=str(data if k=='S0' else run/'data'/k)) for k,v in preparation.PARTITIONS.items()},
        conditions=preparation.CONDITIONS,
        inputs=dict(source_run=str(source),pilot_run=str(pilot),confirmation_run=str(confirmation),data_dir=str(data),
                    prepared_manifest_sha256=builder.sha256(prepared/'manifest.json')),
        scientific_source_sha256={str(p.relative_to(runtime)):builder.sha256(p) for p in sorted((runtime/'revision').rglob('*.py'))})
    protocol=run/'protocol.json';put(protocol,design)
    return dict(runtime=runtime,run=run,data_dir=data,protocol=protocol),[source,pilot,confirmation]


def test_source_conservation_all_conditions_and_data_routing(inputs):
    args,roots=inputs
    original={str(p):builder.sha256(p) for p in (args['data_dir']/'prepared').glob('*')}
    prepared=preparation.prepare(**args)
    assert prepared['all_pools_at_least_eight'] and len(prepared['source_scene_blocks'])==8
    assert all(record['exact_original_bank_match'] for record in prepared['source_scene_blocks'])
    assert all(builder.sha256(path)==checksum for path,checksum in original.items())
    assert (args['run']/'data/S2/prepared/scene7.npy').is_symlink()
    frozen=builder.build(**args,python='/venv/bin/python')
    assert (frozen['jobs'],frozen['records'],frozen['trained_models'],frozen['initialization_controls'])==(150,600,450,150)
    jobs=json.loads((args['run']/'manifest.json').read_text())
    assert len({(j['metadata']['condition'],j['metadata']['seed']) for j in jobs})==150
    assert all(j['metadata']['seed']==50 for j in jobs[:15])
    for job in jobs:
        metadata=job['metadata'];command=job['command'];cfg=json.loads(Path(command[command.index('--config')+1]).read_text())
        assert command[0]=='/venv/bin/python'
        assert command[command.index('--data-dir')+1]==frozen['partition_data_dirs'][metadata['partition']]
        assert cfg['condition']==metadata['condition'] and cfg['dilation']==metadata['dilation']
        assert 'partition' not in cfg and 'data_dir' not in cfg
    assert queue_runner.verify_freeze(args['run'],args['runtime'])['records']==600
    with pytest.raises(FileExistsError):builder.build(**args)
    with pytest.raises(FileExistsError):preparation.prepare(**args)


@pytest.mark.parametrize('root_index',[0,1,2])
def test_reject_seed_reuse_in_every_historical_cohort(inputs,root_index):
    args,roots=inputs
    put(roots[root_index]/'configs'/'used_seed.json',{'seed':50})
    with pytest.raises(ValueError,match='already used'):builder.build(**args)
    assert not (args['run']/'manifest.json').exists()
    assert not (args['run']/'configs').exists()


def test_insufficient_pools_and_altered_scene_source_fail_closed(inputs):
    args,_=inputs
    blocks={1:np.linspace(0,1,100)[:,None],2:np.full((100,1),.5)}
    with pytest.raises(ValueError,match='Insufficient category'):
        preparation.pool_support(blocks,{'train':[1],'validation':[2],'test':[1]},lambda x:x[:,0])
    scene=args['data_dir']/'prepared/scene7.npy'
    with scene.open('ab') as stream:stream.write(b'changed')
    with pytest.raises(ValueError,match='Original scene changed'):preparation.prepare(**args)
    assert not (args['run']/'data').exists()


def test_freeze_rejects_retargeted_scene_symlink(inputs):
    args,_=inputs
    preparation.prepare(**args);builder.build(**args)
    link=args['run']/'data/S1/prepared/scene1.npy'
    duplicate=args['run']/'identical_scene1.npy';shutil.copyfile(link,duplicate)
    link.unlink();link.symlink_to(duplicate)
    with pytest.raises(ValueError,match='changed'):queue_runner.verify_freeze(args['run'],args['runtime'])


def test_full_600_record_audit_pairs_trials_within_partition_only(inputs):
    args,roots=inputs
    preparation.prepare(**args);freeze=builder.build(**args)
    null={'threshold':.5,'legacy_threshold':.6}
    put(roots[0]/'nulls/k8-b4.json',null);put(args['run']/'nulls/k8-b4.json',null)
    from revision.data import Bank
    from revision.models import make_model
    data={key:Bank(path) for key,path in freeze['partition_data_dirs'].items()}
    initial={}
    conditions={c['condition']:c for c in preparation.CONDITIONS}
    for path in (args['run']/'configs').glob('*.json'):
        cfg=json.loads(path.read_text());job=args['run']/'jobs'/cfg['id'];partition=conditions[cfg['condition']]['partition']
        put(job/'config.json',cfg)
        put(job/'trial_metadata.json',{'seed':cfg['seed'],'partition':partition})
        put(job/'provenance.json',dict(config_sha256=audit.config_digest(cfg),source_sha256=json.loads(args['protocol'].read_text())['scientific_source_sha256'],
             device='mps',analysis_device='cpu',data=data[partition].manifest,**freeze['environment']))
        put(job/'done.json',dict(status='complete',config_sha256=audit.config_digest(cfg),models=builder.MODES))
        for mode in builder.MODES:
            key=(cfg['seed'],mode)
            if key not in initial:initial[key]=make_model(cfg,cfg['seed'],'regress' if mode=='regress' else 'classify').state_dict()
            row=dict(config=cfg,mode=mode,seed=cfg['seed'],training_device='cpu_initialization' if mode=='untrained' else 'mps',
                analysis_device='cpu',precision='float32',learning_curve=[] if mode=='untrained' else [dict(epoch=i,loss=.2) for i in range(1,81)],
                metrics={'null_threshold':.5,'legacy':{'threshold':.6},'n_filters':8},cardinal_axes_reference_lms=data[partition].gray().tolist())
            put(job/f'{mode}.json',row);torch.save(dict(config=cfg,mode=mode,initial_state_dict=initial[key],state_dict=initial[key]),job/f'{mode}.pt')
    result=audit.audit(args['run'],args['runtime'])
    assert result['status']=='passed' and result['model_checkpoints']==600
    assert result['deterministically_regenerated_initializations']==40
    assert result['partition_data_dirs']==freeze['partition_data_dirs']
    assert str(args['run']/'data/S1/prepared/test_bank.npy') in result['source_files_sha256']
    put(args['run']/'jobs/E1_S0_p9_d1_s50/trial_metadata.json',{'wrong':'pairing'})
    with pytest.raises(ValueError,match='within partition'):
        audit.audit(args['run'],args['runtime'],args['run']/'tampered_audit.json')
    assert not (args['run']/'tampered_audit.json').exists()


def test_complete_record_and_tensor_guards():
    config={'seed':50};null={'threshold':.5,'legacy_threshold':.6}
    row=dict(config=config,mode='classify',seed=50,training_device='mps',analysis_device='cpu',precision='float32',
        learning_curve=[dict(epoch=i,loss=.2) for i in range(1,81)],metrics={'null_threshold':.5,'legacy':{'threshold':.6},'n_filters':8})
    audit.check_record(row,config,'classify',null)
    row['learning_curve'].pop()
    with pytest.raises(ValueError,match='incomplete'):audit.check_record(row,config,'classify',null)
    state={'weight':torch.ones(2)};checkpoint=dict(config=config,mode='classify',initial_state_dict=state,state_dict={'weight':torch.tensor([float('nan'),1.])})
    with pytest.raises(ValueError,match='Invalid final tensor'):audit.check_checkpoint(checkpoint,config,'classify',state,torch)


def test_queue_pilot_limit_resume_and_resource_guard(tmp_path):
    runtime=Path(__file__).resolve().parents[1]
    run=tmp_path/'smoke_run';run.mkdir()
    jobs=[]
    for i in range(3):
        ident=f'smoke{i}'
        command=[sys.executable,'-c',
                 'import pathlib,json,time;time.sleep(.15);p=pathlib.Path('+repr(str(run/'jobs'/ident/'done.json'))+');p.parent.mkdir(parents=True);p.write_text(json.dumps({"seconds":.15}))']
        jobs.append(dict(id=ident,command=command,depends_on=[],metadata={'condition':f'p{i}_fixed'}))
    put(run/'manifest.json',jobs)
    put(run/'freeze.json',dict(runtime=str(runtime),run=str(run),files={str(run/'manifest.json'):builder.sha256(run/'manifest.json')},prepared_data={}))
    base=[sys.executable,str(SCRIPTS/'queue_runner.py'),'run','--run',str(run),'--runtime',str(runtime)]
    first=subprocess.run(base+['--max-jobs','1'],capture_output=True,text=True,timeout=20)
    assert first.returncode==0,first.stderr
    status=json.loads((run/'queue'/'status.json').read_text())
    assert sum(r['status']=='completed' for r in status['jobs'].values())==1
    second=subprocess.run(base,capture_output=True,text=True,timeout=20)
    assert second.returncode==0,second.stderr
    status=json.loads((run/'queue'/'status.json').read_text())
    assert status['queue_state']=='completed'
    assert all(r['attempts']==1 for r in status['jobs'].values())
    assert status['limits']['cpu_cores']==6 and status['limits']['workers']==4
    invalid=subprocess.run(base+['--workers','5'],capture_output=True,text=True,timeout=10)
    assert invalid.returncode!=0 and 'Invalid worker' in invalid.stderr

