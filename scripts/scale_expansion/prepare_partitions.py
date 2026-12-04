"""Build fixed scene-partition banks from exactly the original per-scene samples.

No image, sample, clipping rule or scientific worker is changed. S0 uses the
original prepared directory. S1-S3 have new banks and manifests; their scene
symlinks are consumed read-only by the unchanged Bank loader.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='2'
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np

PARTITIONS = {
    'S0': {'train':[1,2,4,5], 'validation':[3,6], 'test':[7,8]},
    'S1': {'train':[1,2,7,8], 'validation':[4,5], 'test':[3,6]},
    'S2': {'train':[3,6,7,8], 'validation':[1,2], 'test':[4,5]},
    'S3': {'train':[3,4,5,6], 'validation':[7,8], 'test':[1,2]},
}
CONDITIONS = [dict(condition=f'{partition}_p{size}_d1', partition=partition,
                   patch_size=size,dilation=1)
              for partition in PARTITIONS for size in (9,15,45)] + [
    dict(condition=f'S0_p{size}_d{dilation}',partition='S0',patch_size=size,dilation=dilation)
    for size,dilation in ((27,1),(27,3),(45,5))]


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:
        json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')


def validate_layout(design,run,data_dir):
    if design.get('study')!='scale_scene_support_expansion':raise ValueError('Unexpected expansion study')
    if set(design['partitions'])!=set(PARTITIONS):raise ValueError('Require all four fixed partitions')
    for key,splits in PARTITIONS.items():
        supplied=design['partitions'][key]
        if any(supplied.get(split)!=scenes for split,scenes in splits.items()):
            raise ValueError(f'Unexpected scene membership/order for {key}')
        expected=data_dir if key=='S0' else run/'data'/key
        if Path(supplied['data_dir']).resolve()!=expected.resolve():
            raise ValueError(f'Unexpected data directory for {key}')
    supplied_conditions=design['conditions']
    if len(supplied_conditions)!=15 or {c['condition'] for c in supplied_conditions}!={c['condition'] for c in CONDITIONS}:
        raise ValueError('Require all fifteen fixed conditions')
    canonical={c['condition']:c for c in CONDITIONS}
    if any(c!=canonical[c['condition']] for c in supplied_conditions):
        raise ValueError('Condition metadata differs from fixed expansion')
    if Path(design['inputs']['data_dir']).resolve()!=data_dir.resolve():raise ValueError('Source data directory differs')


def source_blocks(data_dir,manifest):
    """Reconstruct each scene sample and prove it is the original bank segment."""
    prepared=data_dir/'prepared';blocks={};records=[];files={}
    scene_records={record['scene']:record for record in manifest['scenes']}
    for split,names in manifest['splits'].items():
        bank_path=prepared/f'{split}_bank.npy';bank=np.load(bank_path,mmap_mode='r')
        if bank.shape!=(10000*len(names),31):raise ValueError('Unexpected original bank shape')
        files[str(bank_path)]=sha256(bank_path)
        for offset,name in enumerate(names):
            path=prepared/f'{name}.npy';checksum=sha256(path)
            if checksum!=scene_records[name]['prepared_sha256']:raise ValueError(f'Original scene changed: {name}')
            cube=np.load(path,mmap_mode='r');flat=cube.reshape(-1,31)
            scene=int(name.removeprefix('scene'))
            selected=np.random.default_rng(20261119+scene).choice(len(flat),10000,replace=False)
            block=np.asarray(flat[selected])
            if not np.array_equal(block,bank[offset*10000:(offset+1)*10000]):
                raise ValueError(f'Original per-scene bank reconstruction differs: {name}')
            blocks[scene]=block;files[str(path)]=checksum
            records.append(dict(scene=name,original_split=split,original_offset=offset*10000,
                                spectra=10000,reconstruction_seed=20261119+scene,
                                exact_original_bank_match=True,scene_sha256=checksum,
                                sample_bytes_sha256=hashlib.sha256(block.tobytes()).hexdigest()))
    if set(blocks)!=set(range(1,9)):raise ValueError('Require all eight original scene blocks')
    return blocks,records,files


def pool_support(blocks,splits,by):
    banks={split:np.concatenate([blocks[scene] for scene in scenes]) for split,scenes in splits.items()}
    thresholds=np.quantile(by(banks['train']),[.25,.75])
    support={}
    for split,bank in banks.items():
        coordinates=by(bank)
        low=int((coordinates<=thresholds[0]).sum());high=int((coordinates>=thresholds[1]).sum())
        if min(low,high)<8:raise ValueError(f'Insufficient category support in {split}: {low}/{high}')
        support[split]=dict(total_spectra=len(bank),low_category_pool=low,high_category_pool=high,
                            per_scene=[dict(scene=scene,
                                low_category_pool=int((by(blocks[scene])<=thresholds[0]).sum()),
                                high_category_pool=int((by(blocks[scene])>=thresholds[1]).sum())) for scene in splits[split]])
    return banks,thresholds.tolist(),support


def prepare(runtime,run,data_dir,protocol):
    runtime,run,data_dir,protocol=map(lambda p:Path(p).resolve(),(runtime,run,data_dir,protocol))
    output=run/'partition_preparation.json'
    if output.exists() or (run/'data').exists():raise FileExistsError('Partition preparation already exists; preserve it')
    design=json.loads(protocol.read_text());validate_layout(design,run,data_dir)
    if any(run==p or run in p.parents or p in run.parents for p in (runtime,data_dir)):
        raise ValueError('Run must be separate from source data and runtime')
    scientific={str(p.relative_to(runtime)):sha256(p) for p in sorted((runtime/'revision').rglob('*.py'))}
    if scientific!=design['scientific_source_sha256']:raise ValueError('Scientific source differs from protocol')
    source_manifest=data_dir/'prepared'/'manifest.json'
    if sha256(source_manifest)!=design['inputs']['prepared_manifest_sha256']:raise ValueError('Original manifest differs')
    manifest=json.loads(source_manifest.read_text())
    if manifest['splits']!={k:[f'scene{i}' for i in v] for k,v in PARTITIONS['S0'].items()}:
        raise ValueError('Original partition changed')
    sys.path.insert(0,str(runtime))
    from revision.data import Bank
    blocks,source_records,source_files=source_blocks(data_dir,manifest)
    source_files[str(source_manifest)]=sha256(source_manifest)
    pending={key:pool_support(blocks,splits,Bank.by) for key,splits in PARTITIONS.items()}
    # Validate every pool before creating a derived bank.
    partition_records={}
    for key,splits in PARTITIONS.items():
        banks,thresholds,support=pending[key]
        destination=Path(design['partitions'][key]['data_dir']).resolve();prepared=destination/'prepared'
        if key!='S0':
            prepared.mkdir(parents=True,exist_ok=False)
            for scene in range(1,9):
                (prepared/f'scene{scene}.npy').symlink_to(data_dir/'prepared'/f'scene{scene}.npy')
            for split,bank in banks.items():
                with (prepared/f'{split}_bank.npy').open('xb') as stream:np.save(stream,bank)
            derived=dict(manifest,splits={split:[f'scene{i}' for i in scenes] for split,scenes in splits.items()},
                         split_rationale='Internally specified scene-partition sensitivity after the size-confirmation study; disjoint scene roles, fixed per-scene samples and unchanged preprocessing.',
                         partition_sensitivity=dict(partition=key,original_manifest_sha256=sha256(source_manifest),
                             source_sample_policy='Exactly 10000 original sampled spectra per scene; same samples in every role.',
                             training_category_thresholds=thresholds))
            write_json(prepared/'manifest.json',derived)
        files=[prepared/'manifest.json',*[prepared/f'{split}_bank.npy' for split in ('train','validation','test')],
               *[prepared/f'scene{scene}.npy' for scene in range(1,9)]]
        partition_records[key]=dict(data_dir=str(destination),splits=splits,training_category_thresholds=thresholds,
                                    pool_support=support,manifest_sha256=sha256(prepared/'manifest.json'),
                                    prepared_files_sha256={str(p):sha256(p) for p in files})
        if key!='S0':
            provenance=destination/'provenance.json'
            write_json(provenance,dict(partition=key,protocol=str(protocol),protocol_sha256=sha256(protocol),
                original_data_dir=str(data_dir),source_blocks=source_records,
                prepared_files_sha256=partition_records[key]['prepared_files_sha256'],
                no_original_data_modified=True,scene_symlinks='Consumed read-only by unchanged scientific Bank loader; targets retain original permissions.'))
            partition_records[key]['provenance_path']=str(provenance)
    result=dict(status='prepared',generated_at_utc=datetime.now(timezone.utc).isoformat(),study=design['study'],
                protocol=str(protocol),protocol_sha256=sha256(protocol),runtime=str(runtime),source_data_dir=str(data_dir),
                partitions=partition_records,source_scene_blocks=source_records,source_files_sha256=source_files,
                preparation_script_sha256=sha256(__file__),all_pools_at_least_eight=True,
                interpretation='Thresholds use each partition\'s training data only. This is partition sensitivity, not fixed-label transfer; individual scenes need not contain both categories.')
    write_json(output,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('runtime','run','data-dir','protocol'):p.add_argument('--'+name,required=True,type=Path)
    args=p.parse_args();result=prepare(args.runtime,args.run,args.data_dir,args.protocol)
    print(json.dumps(dict(status=result['status'],partitions={k:{'training_thresholds':v['training_category_thresholds'],'pool_support':v['pool_support']} for k,v in result['partitions'].items()}),indent=2))


if __name__=='__main__':main()
