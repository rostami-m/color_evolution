#!/usr/bin/env python3
"""Build a complete portable 1,180-job replication from externally prepared scenes.

Historical input directories contain only published configuration metadata and
the original null calibration. Historical checkpoints are not needed. No model
is trained by this command, and existing runs/protocols are never overwritten.
"""
import argparse
from datetime import datetime,timezone
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as stream:
        json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(workspace,data_dir,backend='mps'):
    from scale_bundle import verify
    verify(ROOT)
    workspace,data_dir=Path(workspace).resolve(),Path(data_dir).resolve()
    if workspace.exists():
        raise FileExistsError('Choose a new workspace; preserve existing partial/frozen outputs')
    if workspace==ROOT or ROOT in workspace.parents or workspace in ROOT.parents:
        raise ValueError('Replication workspace must be outside the source-code directory')
    if workspace==data_dir or workspace in data_dir.parents or data_dir in workspace.parents:
        raise ValueError('Prepared source data and replication workspace must be separate')
    data_manifest=data_dir/'prepared/manifest.json'
    if not data_manifest.is_file():
        raise FileNotFoundError('Run python -m revision.prepare_data --data-dir PATH first')
    builder=module('portable_mechanism_builder',ROOT/'scripts/scale_mechanism/builder.py')
    partitioner=module('portable_partitions',ROOT/'scripts/scale_expansion/prepare_partitions.py')
    scientific={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'revision').rglob('*.py'))}
    archive=ROOT/'reproducibility/cohorts'
    roots={name:workspace/'historical_metadata'/name for name in ('production','scale_pilot','scale_confirmation','scale_expansion')}
    for name,destination in roots.items():
        configs=json.loads(gzip.decompress((archive/name/'configs.json.gz').read_bytes()))
        for filename,value in configs.items():
            if Path(filename).name!=filename:raise ValueError('Invalid archived configuration filename')
            write(destination/'configs'/filename,value)
    source=roots['production']
    (source/'nulls').mkdir()
    shutil.copyfile(archive/'production/nulls/k8-b4.json',source/'nulls/k8-b4.json')
    reference=json.loads((archive/'production/reference_environment.json').read_text())
    write(source/'jobs/E1_p27_fixed_s00/provenance.json',reference)
    write(workspace/'historical_metadata/README.json',dict(
        purpose='Public historical configuration metadata only; these directories are not newly completed training runs.',
        source_release='visionresearch-scale-mechanism-20261204',checkpoints_included=False))
    # Exact original 10,000 spectra/scene are reconstructed and compared with S0
    # before concatenating them into the three alternate scene partitions.
    expansion=roots['scale_expansion']
    partition_protocol=json.loads((archive/'scale_expansion/protocol.json').read_text())
    partition_protocol['scientific_source_sha256']=scientific
    partition_protocol['inputs']['data_dir']=str(data_dir)
    partition_protocol['inputs']['prepared_manifest_sha256']=sha(data_manifest)
    for key,splits in builder.PARTITIONS.items():
        partition_protocol['partitions'][key]=dict(splits,data_dir=str(data_dir if key=='S0' else expansion/'data'/key))
    pp=workspace/'partition_protocol.json';write(pp,partition_protocol)
    prepared=partitioner.prepare(ROOT,expansion,data_dir,pp)
    protocol=json.loads((archive/'scale_mechanism/protocol.json').read_text())
    protocol.update(scientific_source_sha256=scientific,
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        replication=dict(allow_new_environment=True,backend=backend,
            published_protocol_sha256=sha(archive/'scale_mechanism/protocol.json'),
            statement='New complete-cohort replication, never pooled with published fitted weights. Numerical outcomes can differ across backend/software.'))
    protocol['training']['training_device']=backend
    protocol['training']['template_config_sha256']=sha(source/'configs/E1_p27_fixed_s00.json')
    protocol['inputs'].update(source_run=str(source),pilot_run=str(roots['scale_pilot']),
        confirmation_run=str(roots['scale_confirmation']),expansion_run=str(expansion),data_dir=str(data_dir),
        original_null_sha256=sha(source/'nulls/k8-b4.json'),
        prepared_manifest_sha256=sha(data_manifest),
        partition_preparation_sha256=sha(expansion/'partition_preparation.json'))
    protocol['partitions']={key:dict(builder.PARTITIONS[key],data_dir=value['data_dir'])
                            for key,value in prepared['partitions'].items()}
    run=workspace/'mechanism';protocol_path=run/'protocol.json';write(protocol_path,protocol)
    result=builder.build(ROOT,run,protocol_path)
    write(workspace/'replication_manifest.json',dict(status='built_not_trained',run=str(run),
        backend=backend,jobs=result['jobs'],records=result['records'],runtime=str(ROOT),
        original_environment_preserved=True,source_data_unmodified=True))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace',required=True,type=Path)
    parser.add_argument('--data-dir',required=True,type=Path)
    parser.add_argument('--backend',choices=['mps','cpu'],default='mps')
    args=parser.parse_args();result=prepare(args.workspace,args.data_dir,args.backend)
    print(json.dumps({k:result[k]for k in ('run','jobs','records','trained_models','initialization_controls','training_backend')},indent=2))


if __name__=='__main__':main()
