#!/usr/bin/env python3
"""Completion audit for the frozen scale-mechanism study.

Run before either native or frozen-checkpoint analysis. Incomplete/invalid runs
produce no audit file. This audit script is included in the pretraining source freeze.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

MODES = ('untrained', 'classify', 'regress', 'shuffled')
SEEDS = tuple(range(60, 80))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def config_digest(config):
    # Exactly revision.common.digest, not the raw JSON file checksum.
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_done(done, config):
    require(done.get('status') == 'complete', 'Job completion marker is not complete')
    require(done.get('config_sha256') == config_digest(config), 'Completion configuration digest differs')
    require(done.get('models') == config['models'], 'Completion marker mode list differs')


def check_record(row, config, mode, null):
    require(row.get('config') == config, 'Result configuration differs from frozen configuration')
    require(row.get('mode') == mode and row.get('seed') == config['seed'], 'Result mode/seed mismatch')
    expected_device = 'cpu_initialization' if mode == 'untrained' else config.get('training_device','mps')
    require(row.get('training_device') == expected_device, 'Result training backend differs')
    require(row.get('analysis_device') == 'cpu' and row.get('precision') == 'float32',
            'Result analysis backend or precision differs')
    curve = row.get('learning_curve')
    if mode == 'untrained':
        require(curve == [], 'Initialization control has a training curve')
    else:
        require(isinstance(curve, list) and len(curve) == config['epochs'], 'Training curve is incomplete')
        require([point.get('epoch') for point in curve] == list(range(1, config['epochs'] + 1)),
                'Training epochs are missing, duplicated, or reordered')
        require(all(isinstance(point.get('loss'), (int, float)) and math.isfinite(point['loss'])
                    for point in curve), 'Nonfinite training loss')
    metrics = row.get('metrics', {})
    require(metrics.get('null_threshold') == null['threshold'], 'Normalized null threshold changed')
    require(metrics.get('legacy', {}).get('threshold') == null['legacy_threshold'],
            'Amplitude-based null threshold changed')
    require(metrics.get('n_filters') == 8, 'Unexpected first-layer filter count')


def check_checkpoint(checkpoint, config, mode, reference_initial, torch):
    require(checkpoint.get('config') == config and checkpoint.get('mode') == mode,
            'Checkpoint configuration or mode mismatch')
    initial = checkpoint.get('initial_state_dict', {})
    state = checkpoint.get('state_dict', {})
    require(set(initial) == set(reference_initial) == set(state) and bool(state),
            'Checkpoint tensor keys differ from expected same-seed initialization')
    for key in reference_initial:
        require(torch.is_tensor(initial[key]) and torch.is_tensor(state[key]), 'Nontensor checkpoint state')
        require(initial[key].dtype == torch.float32 and state[key].dtype == torch.float32,
                'Checkpoint tensor precision differs')
        require(torch.equal(initial[key], reference_initial[key]),
                f'Initialization differs from deterministically regenerated same-seed/mode model: {key}')
        require(state[key].shape == initial[key].shape and bool(torch.isfinite(state[key]).all()),
                f'Invalid final tensor: {key}')
        if mode == 'untrained':
            require(torch.equal(state[key], initial[key]), 'Initialization control weights were changed')


def audit(run, runtime, output=None):
    run,runtime=Path(run).resolve(),Path(runtime).resolve()
    output=Path(output).resolve() if output else run/'completion_audit.json'
    require(not output.exists(),'Audit output exists; preserve it or select a new path')
    sys.path.insert(0,str(runtime/'scripts/scale_mechanism'))
    from builder import make_design,validate_protocol,historical_config_index,configuration
    from queue_runner import verify_freeze
    freeze=verify_freeze(run,runtime)
    hashes={**freeze['files'],str(run/'freeze.json'):sha256(run/'freeze.json')}
    def read(path):
        path=Path(path);hashes[str(path)]=sha256(path)
        return json.loads(path.read_text())
    protocol=read(freeze['protocol']);backend=protocol['training'].get('training_device','mps')
    design=make_design(backend);validate_protocol(protocol,design)
    require(read(run/'design.json')==design,'Frozen declarative design differs')
    roots=[Path(protocol['inputs'][key]).resolve() for key in ('source_run','pilot_run','confirmation_run','expansion_run')]
    require(all(not(output==root or root in output.parents) for root in [runtime,*roots]),
            'Audit must not write frozen code or historical runs')
    require(historical_config_index(roots,SEEDS)==read(run/'historical_config_index.json'),
            'Historical configuration index changed')
    template=read(roots[0]/'configs/E1_p27_fixed_s00.json');template.setdefault('models',list(MODES))
    template=dict(template,training_device=backend)
    expected={}
    for arm in design['conditions']:
        for seed in arm['seeds']:
            cfg=configuration(arm,seed,template);expected[cfg['id']]=(cfg,arm)
    manifest=read(run/'manifest.json');planned=set(expected)
    require(len(manifest)==1180 and {job['id'] for job in manifest}==planned,'Manifest coverage differs')
    require({p.stem for p in (run/'configs').glob('*.json')}==planned,'Extra or missing configurations')
    require((run/'jobs').is_dir(),'Job directory missing')
    require({p.name for p in (run/'jobs').iterdir() if p.is_dir()}==planned,'Extra or missing jobs')
    missing=[]
    for ident,(cfg,arm) in expected.items():
        require(read(run/'configs'/f'{ident}.json')==cfg,'Frozen configuration differs from fixed design')
        job=run/'jobs'/ident
        require({p.stem for p in job.glob('*.pt')}==set(cfg['models']),'Extra or missing checkpoint modes')
        require({p.stem for p in job.glob('*.json') if p.stem in MODES}==set(cfg['models']),
                'Extra or missing result modes')
        for name in ('done.json','config.json','provenance.json','trial_metadata.json',
                     *(f'{mode}.{ext}' for mode in cfg['models'] for ext in ('json','pt'))):
            path=job/name
            if not path.is_file() or path.stat().st_size==0:missing.append(str(path))
    require(not missing,'Incomplete study artifacts; no audit written: '+str(missing[:8]))
    original_null=read(roots[0]/'nulls/k8-b4.json')
    require(read(run/'nulls/k8-b4.json')==original_null,'Full null calibration differs from original')
    verified={}
    for name,record in freeze['prepared_data'].items():
        real=Path(name).resolve()
        if real not in verified:verified[real]=sha256(name)
        require(verified[real]==record['sha256'],f'Prepared data changed: {name}')
        hashes[name]=record['sha256']
    sys.path.insert(0,str(runtime))
    import torch
    import numpy as np
    from revision.models import make_model
    from revision.data import Bank
    torch.set_num_threads(2)
    partition_manifests={};partition_grays={}
    for partition,data_dir in freeze['partition_data_dirs'].items():
        partition_manifests[partition]=read(Path(data_dir)/'prepared/manifest.json')
        partition_grays[partition]=Bank(data_dir,synthetic=False).gray()
    manifest_by_id={j['id']:j for j in manifest}
    core_ids={ident for ident,(_,arm) in expected.items() if arm['family'] in ('core','support')}
    initial_states={};body_states={};metadata_by_pair={};passed=[]
    for ident,(cfg,arm) in expected.items():
        job=run/'jobs'/ident;partition=arm['partition'];entry=manifest_by_id[ident]
        check_done(read(job/'done.json'),cfg)
        require(read(job/'config.json')==cfg,'Worker configuration differs')
        require(entry['metadata']['partition']==partition,'Manifest partition differs')
        require(entry['metadata']['family']==arm['family'],'Manifest family differs')
        require(entry['metadata']['data_dir']==freeze['partition_data_dirs'][partition],'Manifest data path differs')
        command=entry['command']
        require(command[command.index('--data-dir')+1]==freeze['partition_data_dirs'][partition],
                'Worker data path differs')
        require(set(entry['depends_on'])==(set() if arm['family'] in ('core','support') else core_ids),
                'Stage dependency coverage differs')
        metadata=read(job/'trial_metadata.json');key=(partition,cfg['seed'])
        metadata_by_pair.setdefault(key,metadata)
        require(metadata==metadata_by_pair[key],f'Trial metadata differs within partition/seed: {ident}')
        provenance=read(job/'provenance.json')
        require(provenance.get('config_sha256')==config_digest(cfg),'Provenance configuration differs')
        require(provenance.get('data')==partition_manifests[partition],'Worker partition manifest differs')
        require(provenance.get('source_sha256')==protocol['scientific_source_sha256'],'Worker source differs')
        require(provenance.get('device')==backend and provenance.get('analysis_device')=='cpu',
                'Worker backend differs')
        require(provenance.get('precision')=='float32' and provenance.get('torch_threads')==2,
                'Worker precision/thread budget differs')
        require(all(provenance.get(k)==v for k,v in freeze['environment'].items()),'Worker environment differs')
        for mode in cfg['models']:
            row=read(job/f'{mode}.json');check_record(row,cfg,mode,original_null)
            require(np.array_equal(np.asarray(row.get('cardinal_axes_reference_lms')),partition_grays[partition]),
                    'Reference gray differs from partition bank')
            path=job/f'{mode}.pt';hashes[str(path)]=sha256(path)
            checkpoint=torch.load(path,map_location='cpu',weights_only=True)
            key=(cfg['seed'],mode,arm['readout'])
            if key not in initial_states:
                objective='regress' if mode=='regress' else 'classify'
                initial_states[key]=make_model(cfg,cfg['seed'],objective).state_dict()
            check_checkpoint(checkpoint,cfg,mode,initial_states[key],torch)
            body={k:v for k,v in checkpoint['initial_state_dict'].items() if k.startswith(('conv1.','bottleneck.'))}
            require(len(body)==4,'Expected convolutional body is missing')
            body_states.setdefault(cfg['seed'],body)
            require(all(torch.equal(v,body_states[cfg['seed']][k]) for k,v in body.items()),
                    'Initial shared convolutional body differs across conditions/objectives/readouts')
            passed.append(dict(job=ident,mode=mode,seed=cfg['seed'],condition=cfg['condition'],family=arm['family'],
                partition=partition,patch_size=cfg['patch_size'],dilation=cfg['dilation'],readout=arm['readout'],
                padding_mode=arm['padding_mode'],noise=arm['noise'],surround_mode=arm['surround_mode'],epochs=cfg['epochs'],
                data_dir=freeze['partition_data_dirs'][partition],checkpoint_sha256=hashes[str(path)]))
    require(len(passed)==4480,'Record count differs')
    verify_freeze(run,runtime)
    result=dict(status='passed',audited_at_utc=datetime.now(timezone.utc).isoformat(),run=str(run),runtime=str(runtime),
        protocol=str(freeze['protocol']),protocol_sha256=sha256(freeze['protocol']),completed_jobs=1180,
        model_json_records=4480,model_checkpoints=4480,trained_models=3420,initialization_controls=1060,
        deterministically_regenerated_initializations=len(initial_states),matched_convolutional_bodies=len(body_states),
        check_counts=dict(frozen_input_audits=2,job_completion_records=1180,model_record_validations=4480,
                          checkpoint_validations=4480,matched_initial_state_dicts=4480,matched_trial_metadata=1180,
                          full_null_calibration_matches=1),
        conditions=design['conditions'],factorial_cells=design['factorial_cells'],partitions=design['partitions'],
        partition_data_dirs=freeze['partition_data_dirs'],condition_data_dirs=freeze['condition_data_dirs'],
        partition_reference_grays={k:v.tolist() for k,v in partition_grays.items()},fresh_seeds=SEEDS,
        historical_seed_overlap=False,per_model=passed,source_files_sha256=hashes,frozen_file_hashes=freeze['files'],
        null_threshold=original_null['threshold'],legacy_null_threshold=original_null['legacy_threshold'],
        checks=['Exact fixed 1180-job/4480-record coverage, identities, modes, configs and dependencies.',
                'Every scientific source, protocol, input and historical seed index verified.',
                'Full initial state matches same seed/objective/readout regeneration; convolutional body matches across all conditions.',
                'Trials share source IDs and illumination metadata within each partition/seed. Neutral and noise/padding changes intentionally alter rendered inputs.',
                'Every trained model has its prescribed 80 or 320 finite-loss epochs; initialization controls have no training and unchanged weights.',
                'All checkpoint tensors are float32 and finite; all native calibrations/reference grays are unchanged.'],
        note='Completion guard only; no training or result filtering. Full-state identity is not claimed across differing readout structures.')
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path);parser.add_argument('--runtime',required=True,type=Path)
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    result=audit(args.run,args.runtime,args.output)
    print(json.dumps({k:result[k] for k in ('status','completed_jobs','model_json_records','model_checkpoints')},indent=2))


if __name__=='__main__':main()


