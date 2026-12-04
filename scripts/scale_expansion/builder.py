"""Freeze 150 fresh-seed scene-partition and receptive-support experiments."""
import argparse
from datetime import datetime,timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
from prepare_partitions import CONDITIONS,PARTITIONS,sha256,write_json,validate_layout

SEEDS=list(range(50,60))
MODES=['untrained','classify','regress','shuffled']


def historical_config_index(roots,seeds):
    index={}
    for root in roots:
        paths=sorted((Path(root)/'configs').glob('*.json'))
        if not paths:raise ValueError(f'Historical configuration index is missing: {root}')
        for path in paths:
            record=json.loads(path.read_text())
            if record.get('seed') in seeds:raise ValueError(f'Expansion seed was already used: {path}')
            index[str(path)]=dict(sha256=sha256(path),seed=record.get('seed'))
    return index


def build(runtime,run,data_dir,protocol,python=None):
    runtime,run,data_dir,protocol=map(lambda p:Path(p).resolve(),(runtime,run,data_dir,protocol))
    python=os.path.abspath(python or sys.executable)
    if (run/'manifest.json').exists() or (run/'freeze.json').exists():raise FileExistsError('Frozen run already exists')
    design=json.loads(protocol.read_text());validate_layout(design,run,data_dir)
    frozen=datetime.fromisoformat(design['frozen_at_utc'].replace('Z','+00:00'))
    if frozen.tzinfo is None or frozen>datetime.now(timezone.utc):raise ValueError('Protocol must have a prior timezone-aware freeze timestamp')
    expected=dict(seeds=SEEDS,noise='iid',models=MODES,n_train=4000,n_validation=800,n_test=1000,epochs=80,
                  batch_size=128,training_device='mps',precision='float32',probes=True,decode=True)
    if any(design['training'].get(k)!=v for k,v in expected.items()):raise ValueError('Frozen scientific training configuration differs')
    roots=[Path(design['inputs'][key]).resolve() for key in ('source_run','pilot_run','confirmation_run')]
    if any(run==p or run in p.parents or p in run.parents for p in (runtime,data_dir,*roots)):
        raise ValueError('New run must be separate from runtime, original data and historical runs')
    history=historical_config_index(roots,SEEDS)
    environment=dict(python=platform.python_version(),torch=version('torch'),numpy=version('numpy'),platform=platform.platform())
    prior=json.loads((roots[0]/'jobs/E1_p27_fixed_s00/provenance.json').read_text())
    if any(prior.get(k)!=v for k,v in environment.items()):raise ValueError('Scientific environment differs from original training')
    scientific={str(p.relative_to(runtime)):sha256(p) for p in sorted((runtime/'revision').rglob('*.py'))}
    if scientific!=design['scientific_source_sha256']:raise ValueError('Scientific runtime differs from protocol')
    preparation_path=run/'partition_preparation.json';preparation=json.loads(preparation_path.read_text())
    if preparation.get('status')!='prepared' or preparation.get('protocol_sha256')!=sha256(protocol):raise ValueError('Partition preparation differs from protocol')
    if preparation.get('preparation_script_sha256')!=sha256(Path(__file__).parent/'prepare_partitions.py'):
        raise ValueError('Partition preparation code changed after data creation')
    required_data={};provenance_paths=[];partition_data_dirs={}
    verified_hashes={}
    for partition,declared in design['partitions'].items():
        record=preparation['partitions'][partition]
        destination=Path(declared['data_dir']).resolve()
        if record['splits']!=PARTITIONS[partition] or Path(record['data_dir']).resolve()!=destination:
            raise ValueError('Partition preparation membership/order/path differs')
        expected_paths={str(destination/'prepared'/'manifest.json'),
                        *[str(destination/'prepared'/f'{split}_bank.npy') for split in ('train','validation','test')],
                        *[str(destination/'prepared'/f'scene{scene}.npy') for scene in range(1,9)]}
        if set(record['prepared_files_sha256'])!=expected_paths:
            raise ValueError('Partition preparation does not cover every required file')
        for name,checksum in record['prepared_files_sha256'].items():
            path=Path(name);real=path.resolve()
            if not path.is_file():raise FileNotFoundError(path)
            if real not in verified_hashes:verified_hashes[real]=sha256(path)
            if verified_hashes[real]!=checksum:raise ValueError(f'Prepared input changed: {path}')
            required_data[path]=checksum
        if record.get('provenance_path'):provenance_paths.append(Path(record['provenance_path']))
        partition_data_dirs[partition]=str(destination)
    template=roots[0]/'configs/E1_p27_fixed_s00.json'
    if sha256(template)!=design['training']['template_config_sha256']:raise ValueError('Original template checksum differs')
    original=json.loads(template.read_text());original.setdefault('models',MODES)
    configs=[];pending=[];jobs=[];condition_data_dirs={}
    # All fifteen arms are visited at every seed, providing early timing for
    # every partition/geometry without outcome-dependent scheduling.
    for seed in SEEDS:
        for arm in CONDITIONS:
            condition=arm['condition'];size=arm['patch_size'];dilation=arm['dilation'];partition=arm['partition']
            ident=f'E1_{condition}_s{seed:02d}'
            config=dict(id=ident,stage='E1',condition=condition,seed=seed,patch_size=size,dilation=dilation,
                        noise='iid',n_train=4000,n_validation=800,n_test=1000,epochs=80,batch_size=128,
                        models=MODES,probes=True,decode=True,training_device='mps')
            normalized=dict(original,id=ident,condition=condition,seed=seed,patch_size=size,dilation=dilation)
            if normalized!=config:raise ValueError('Unexpected scientific template difference')
            path=run/'configs'/f'{ident}.json';configs.append(path);pending.append((path,config))
            condition_data_dirs[condition]=partition_data_dirs[partition]
            jobs.append(dict(id=ident,command=[python,'-m','revision.experiments','--config',str(path),
                '--output',str(run),'--data-dir',partition_data_dirs[partition]],depends_on=[],
                metadata=dict(stage='E1',condition=condition,partition=partition,patch_size=size,dilation=dilation,
                              seed=seed,training_device='mps',data_dir=partition_data_dirs[partition])))
    for path,config in pending:write_json(path,config)
    write_json(run/'manifest.json',jobs);write_json(run/'source_hashes.json',scientific)
    write_json(run/'historical_config_index.json',history)
    script_paths=sorted(Path(__file__).resolve().parent.glob('*.py'))
    files=[protocol,preparation_path,template,*provenance_paths,*configs,run/'manifest.json',run/'source_hashes.json',
           run/'historical_config_index.json',*(runtime/p for p in scientific),*script_paths]
    result=dict(study=design['study'],frozen_at_utc=datetime.now(timezone.utc).isoformat(),protocol=str(protocol),
                runtime=str(runtime),run=str(run),data_dir=str(data_dir),python=python,jobs=150,records=600,
                trained_models=450,initialization_controls=150,seeds=SEEDS,conditions=CONDITIONS,partitions=PARTITIONS,
                partition_data_dirs=partition_data_dirs,condition_data_dirs=condition_data_dirs,
                environment=environment,historical_runs=list(map(str,roots)),files={str(p):sha256(p) for p in files},
                prepared_data={str(p):dict(sha256=checksum,bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,
                                          symlink_target=os.readlink(p) if p.is_symlink() else None)
                               for p,checksum in required_data.items()},
                limits=dict(workers=4,cpu_cores=6,threads_per_worker=2,rss_gib_per_worker=4,mps_gib_per_worker=4,
                            aggregate_reserved_memory_gib=32),
                note='Fresh seeds50..59; all150jobs fixed before training. All scientific revision source unchanged. '
                     'Same original per-scene spectra reused across partitions. Trials pair across geometries within a partition; '
                     'initializations pair across every condition. No outcome-based stopping or exclusions.')
    write_json(run/'freeze.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('runtime','run','data-dir','protocol'):parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--python');args=parser.parse_args()
    result=build(args.runtime,args.run,args.data_dir,args.protocol,args.python)
    print(json.dumps({k:result[k] for k in ('run','jobs','records','trained_models','limits')},indent=2))


if __name__=='__main__':main()
