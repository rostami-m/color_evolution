"""Freeze the specified 1,180-job scale-mechanism study without resampling data."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys

SEEDS = list(range(60, 80))
DIAGNOSTIC_SEEDS = list(range(60, 70))
MODES = ['untrained', 'classify', 'regress', 'shuffled']
PARTITIONS = {
    'S0': {'train':[1,2,4,5], 'validation':[3,6], 'test':[7,8]},
    'S1': {'train':[1,2,7,8], 'validation':[4,5], 'test':[3,6]},
    'S2': {'train':[3,6,7,8], 'validation':[1,2], 'test':[4,5]},
    'S3': {'train':[3,4,5,6], 'validation':[7,8], 'test':[1,2]},
}
TRAINING = dict(seeds=SEEDS, diagnostic_seeds=DIAGNOSTIC_SEEDS, models=MODES,
                noise='iid', n_train=4000, n_validation=800, n_test=1000,
                epochs=80, batch_size=128, training_device='mps', precision='float32',
                probes=True, decode=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''): digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')


def make_design(backend='mps'):
    if backend not in ('mps', 'cpu'):
        raise ValueError('Use an explicit mps or cpu replication backend')
    rows = []; factorial = []
    def add(condition, family, partition, patch_size, dilation=1, seeds=None, **overrides):
        row = dict(condition=condition, family=family, partition=partition, patch_size=patch_size,
                   dilation=dilation, padding_mode='zeros', noise='iid', readout='base',
                   surround_mode='standard', epochs=80, seeds=SEEDS if seeds is None else seeds,
                   models=MODES)
        row.update(overrides); rows.append(row)
    for partition in PARTITIONS:
        for size in (9,15,21,27,45): add(f'{partition}_p{size}_d1', 'core', partition, size)
        for size,dilation in ((27,3),(45,5)):
            add(f'{partition}_p{size}_d{dilation}', 'support', partition, size, dilation)
    for partition in ('S0','S2'):
        for size in (27,45):
            for dilation in (1,size//9):
                for padding in ('zeros','replicate'):
                    for noise in ('iid','coarse'):
                        base=f'{partition}_p{size}_d{dilation}'
                        reused=padding=='zeros' and noise=='iid'
                        condition=base if reused else f'{base}_pad{padding}_noise{noise}'
                        factorial.append(dict(partition=partition,patch_size=size,dilation=dilation,
                                              padding_mode=padding,noise=noise,condition=condition,
                                              seeds=DIAGNOSTIC_SEEDS,reuses_core_or_support=reused))
                        if not reused:
                            add(condition,'factorial',partition,size,dilation,DIAGNOSTIC_SEEDS,
                                padding_mode=padding,noise=noise)
        for size in (9,15,21,27,45):
            for readout in ('center_only','learned_b'):
                add(f'{partition}_p{size}_d1_readout_{readout}','readout',partition,size,
                    seeds=DIAGNOSTIC_SEEDS,readout=readout)
        for size in (9,27,45):
            add(f'{partition}_p{size}_d1_neutral','neutral',partition,size,
                seeds=DIAGNOSTIC_SEEDS,surround_mode='neutral')
    for partition in PARTITIONS:
        for size in (9,27,45):
            add(f'{partition}_p{size}_d1_epochs320','extended_training',partition,size,
                seeds=DIAGNOSTIC_SEEDS,epochs=320,models=['classify','regress'])
    counts=Counter()
    for row in rows: counts[row['family']]+=len(row['seeds'])
    records=sum(len(r['seeds'])*len(r['models']) for r in rows)
    initial=sum(len(r['seeds']) for r in rows if 'untrained' in r['models'])
    return dict(study='scale_mechanism_full',conditions=rows,factorial_cells=factorial,
                counts=dict(jobs=sum(counts.values()),records=records,trained_models=records-initial,
                            initialization_controls=initial,jobs_by_family=dict(counts),
                            factorial_cells_with_seeds=320,factorial_reused_jobs=80),
                training=dict(TRAINING, training_device=backend),partitions=PARTITIONS,
                scheduling='All core and support jobs precede auxiliary jobs; sizes interleave within each seed.')


def configuration(arm, seed, template):
    if seed not in arm['seeds']: raise ValueError('Seed not planned for this condition')
    cfg=dict(template,id=f"E1_{arm['condition']}_s{seed:02d}",stage='E1',condition=arm['condition'],
             seed=seed,patch_size=arm['patch_size'],dilation=arm['dilation'],noise=arm['noise'],
             epochs=arm['epochs'],models=arm['models'])
    for key,default in (('padding_mode','zeros'),('readout','base'),('surround_mode','standard')):
        if arm[key]!=default: cfg[key]=arm[key]
    return cfg


def historical_config_index(roots, seeds):
    index={}
    for root in roots:
        paths=sorted((Path(root)/'configs').glob('*.json'))
        if not paths: raise ValueError(f'Historical configuration index missing: {root}')
        for path in paths:
            obj=json.loads(path.read_text())
            if obj.get('seed') in seeds: raise ValueError(f'Fresh seed already used: {path}')
            index[str(path)]=dict(sha256=sha256(path),seed=obj.get('seed'))
    return index


def validate_protocol(protocol, design):
    if protocol.get('study')!='scale_mechanism_full': raise ValueError('Unexpected study')
    if any(protocol['training'].get(k)!=v for k,v in design['training'].items()): raise ValueError('Scientific training defaults changed')
    if protocol.get('conditions')!=design['conditions']: raise ValueError('Protocol condition matrix differs')
    if protocol.get('factorial_cells')!=design['factorial_cells']: raise ValueError('Factorial alias matrix differs')
    if protocol.get('counts')!=design['counts']: raise ValueError('Protocol counts differ')
    if set(protocol['partitions'])!=set(PARTITIONS): raise ValueError('Partition coverage differs')
    for partition, splits in PARTITIONS.items():
        if any(protocol['partitions'][partition].get(k)!=v for k,v in splits.items()):
            raise ValueError('Partition scene membership/order changed')


def build(runtime, run, protocol, python=None):
    runtime,run,protocol=map(lambda p:Path(p).resolve(),(runtime,run,protocol))
    python=os.path.abspath(python or sys.executable)
    if any((run/name).exists() for name in ('configs','manifest.json','freeze.json')):
        raise FileExistsError('Run already has frozen configurations; preserve them')
    p=json.loads(protocol.read_text())
    backend=p['training'].get('training_device','mps')
    design=make_design(backend);validate_protocol(p,design)
    design_path=run/'design.json'
    if design_path.exists() and json.loads(design_path.read_text())!=design:
        raise ValueError('Existing design differs')
    frozen=datetime.fromisoformat(p['frozen_at_utc'].replace('Z','+00:00'))
    if frozen.tzinfo is None or frozen>datetime.now(timezone.utc): raise ValueError('Protocol timestamp must precede build')
    roots=[Path(p['inputs'][key]).resolve() for key in ('source_run','pilot_run','confirmation_run','expansion_run')]
    data_dirs={key:str(Path(value['data_dir']).resolve()) for key,value in p['partitions'].items()}
    if any(run==r or run in r.parents or r in run.parents for r in (runtime,*roots,*map(Path,data_dirs.values()))):
        raise ValueError('New run must be separate from code, source data and historical runs')
    history=historical_config_index(roots,SEEDS)
    environment=dict(python=platform.python_version(),torch=version('torch'),numpy=version('numpy'),platform=platform.platform())
    prior=json.loads((roots[0]/'jobs/E1_p27_fixed_s00/provenance.json').read_text())
    environment_diff={k:dict(published=prior.get(k),replication=v) for k,v in environment.items() if prior.get(k)!=v}
    # A new, explicitly labeled replication may use another software/platform
    # environment; every worker within that replication must still match its freeze.
    if environment_diff and not p.get('replication',{}).get('allow_new_environment',False):
        raise ValueError('Scientific environment changed')
    scientific={str(f.relative_to(runtime)):sha256(f) for f in sorted((runtime/'revision').rglob('*.py'))}
    if scientific!=p['scientific_source_sha256']: raise ValueError('Scientific source differs from protocol')
    template_path=roots[0]/'configs/E1_p27_fixed_s00.json'
    if sha256(template_path)!=p['training']['template_config_sha256']: raise ValueError('Original template checksum changed')
    original_null=roots[0]/'nulls/k8-b4.json'
    if sha256(original_null)!=p['inputs']['original_null_sha256']:
        raise ValueError('Original null calibration checksum changed')
    template=json.loads(template_path.read_text());template.setdefault('models',MODES)
    expected=dict(id='E1_p27_fixed_s00',stage='E1',condition='p27_fixed',seed=0,patch_size=27,dilation=1,
                  noise='iid',n_train=4000,n_validation=800,n_test=1000,epochs=80,batch_size=128,
                  models=MODES,probes=True,decode=True,training_device='mps')
    if template!=expected: raise ValueError('Unexpected original scientific template')
    template=dict(template,training_device=backend)
    preparation_path=roots[3]/'partition_preparation.json';preparation=json.loads(preparation_path.read_text())
    if sha256(preparation_path)!=p['inputs']['partition_preparation_sha256']: raise ValueError('Prepared partition provenance changed')
    if preparation.get('status')!='prepared': raise ValueError('Historical partition preparation incomplete')
    if set(preparation['partitions'])!=set(PARTITIONS): raise ValueError('Prepared partition coverage differs')
    data={};verified={};data_provenance=[]
    for partition,record in preparation['partitions'].items():
        destination=Path(data_dirs[partition]);prepared=destination/'prepared'
        if Path(record['data_dir']).resolve()!=destination or record['splits']!=PARTITIONS[partition]:
            raise ValueError('Prepared data path or membership differs')
        actual_manifest=json.loads((prepared/'manifest.json').read_text())
        if actual_manifest.get('splits')!={k:[f'scene{n}' for n in v] for k,v in PARTITIONS[partition].items()}:
            raise ValueError('Prepared manifest membership differs')
        required={str(prepared/'manifest.json'),*[str(prepared/f'{split}_bank.npy') for split in ('train','validation','test')],
                  *[str(prepared/f'scene{n}.npy') for n in range(1,9)]}
        if set(record['prepared_files_sha256'])!=required: raise ValueError('Prepared input coverage differs')
        for name,checksum in record['prepared_files_sha256'].items():
            path=Path(name);real=path.resolve()
            if real not in verified: verified[real]=sha256(path)
            if verified[real]!=checksum: raise ValueError(f'Prepared data changed: {path}')
            data[name]=dict(sha256=checksum,bytes=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,
                            symlink_target=os.readlink(path) if path.is_symlink() else None)
        if record.get('provenance_path'): data_provenance.append(Path(record['provenance_path']))
    jobs=[];pending=[]
    core=[a for a in design['conditions'] if a['family'] in ('core','support')]
    auxiliary=[a for a in design['conditions'] if a['family'] not in ('core','support')]
    core_ids=[f"E1_{a['condition']}_s{s:02d}" for s in SEEDS for a in core]
    for group in (core,auxiliary):
        for seed in SEEDS:
            for arm in group:
                if seed not in arm['seeds']: continue
                cfg=configuration(arm,seed,template);ident=cfg['id'];path=run/'configs'/f'{ident}.json'
                pending.append((path,cfg))
                jobs.append(dict(id=ident,command=[python,'-m','revision.experiments','--config',str(path),
                    '--output',str(run),'--data-dir',data_dirs[arm['partition']]],
                    depends_on=[] if arm['family'] in ('core','support') else core_ids,
                    metadata={**{k:v for k,v in arm.items() if k!='seeds'},'seed':seed,
                              'data_dir':data_dirs[arm['partition']],'training_device':backend,'stage':'E1'}))
    if len(jobs)!=1180: raise ValueError('Internal job count differs')
    for path,cfg in pending: write_json(path,cfg)
    if design_path.exists():
        if json.loads(design_path.read_text())!=design: raise ValueError('Existing design differs')
    else: write_json(design_path,design)
    write_json(run/'manifest.json',jobs);write_json(run/'source_hashes.json',scientific)
    write_json(run/'historical_config_index.json',history)
    files=[protocol,design_path,template_path,original_null,preparation_path,*data_provenance,
           *(path for path,_ in pending),run/'manifest.json',run/'source_hashes.json',run/'historical_config_index.json',
           *(runtime/name for name in scientific),*sorted((runtime/'scripts').rglob('*.py')),
           *sorted((runtime/'reproducibility/scale_mechanism').rglob('*.json'))]
    result=dict(study=p['study'],frozen_at_utc=datetime.now(timezone.utc).isoformat(),protocol=str(protocol),
        runtime=str(runtime),run=str(run),python=python,**design['counts'],seeds=SEEDS,conditions=design['conditions'],
        factorial_cells=design['factorial_cells'],partitions=PARTITIONS,partition_data_dirs=data_dirs,
        condition_data_dirs={a['condition']:data_dirs[a['partition']] for a in design['conditions']},
        environment=environment,published_environment_differences=environment_diff,
        training_backend=backend,historical_runs=list(map(str,roots)),files={str(f):sha256(f) for f in files},prepared_data=data,
        limits=dict(workers=4,cpu_cores=6,threads_per_worker=2,rss_gib_per_worker=4,mps_gib_per_worker=4,
                    aggregate_reserved_memory_gib=32),
        note='Fresh seeds60..79. Existing partition banks reused read-only. No outcome-dependent stopping or exclusions.')
    write_json(run/'freeze.json',result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime',type=Path);parser.add_argument('--run',type=Path);parser.add_argument('--protocol',type=Path)
    parser.add_argument('--python');parser.add_argument('--write-design',type=Path)
    args=parser.parse_args()
    if args.write_design: write_json(args.write_design,make_design());return
    if not all((args.runtime,args.run,args.protocol)): parser.error('Require --runtime --run --protocol')
    result=build(args.runtime,args.run,args.protocol,args.python)
    print(json.dumps({k:result[k] for k in ('run','jobs','records','trained_models','initialization_controls','limits')},indent=2))


if __name__=='__main__':main()
