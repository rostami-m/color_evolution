#!/usr/bin/env python3
"""Relocate a historical follow-up protocol before an independent MPS replication.

Use completed newly regenerated predecessor runs, keeping every cohort separate.
The original scientific builders remain responsible for configuration validation.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
SCRIPTS={'scale_pilot':'intermediate_scale','scale_confirmation':'scale_confirmation','scale_expansion':'scale_expansion'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec);spec.loader.exec_module(obj);return obj


def prepare(study,run,data_dir,source_run,pilot_run=None,confirmation_run=None):
    run,data_dir,source_run=map(lambda p:Path(p).resolve(),(run,data_dir,source_run))
    if run.exists():raise FileExistsError('Choose a new output directory')
    roots=[ROOT,data_dir,source_run,*[Path(x).resolve()for x in (pilot_run,confirmation_run)if x]]
    if any(run==p or run in p.parents or p in run.parents for p in roots):
        raise ValueError('New run must be separate from code, data and predecessor runs')
    proto_path=ROOT/'reproducibility/cohorts'/study/'protocol.json'
    protocol=json.loads(proto_path.read_text())
    protocol['replication']=dict(published_protocol_sha256=sha(proto_path),
        note='New independent replication of the historical design; do not pool with published outcomes.')
    protocol['frozen_at_utc']=datetime.now(timezone.utc).isoformat()
    protocol['scientific_source_sha256']={str(p.relative_to(ROOT)):sha(p)for p in sorted((ROOT/'revision').rglob('*.py'))}
    protocol['inputs'].update(source_run=str(source_run),data_dir=str(data_dir),
        prepared_manifest_sha256=sha(data_dir/'prepared/manifest.json'))
    protocol['training']['template_config_sha256']=sha(source_run/'configs/E1_p27_fixed_s00.json')
    # These historical runners deliberately require the published MPS backend.
    # A full-cohort CPU alternative is provided by prepare_scale_study.py.
    if study!='scale_pilot':
        if pilot_run is None:raise ValueError('This cohort requires a completed --pilot-run')
        pilot=Path(pilot_run).resolve();summary=pilot/'analysis/summary.json'
        protocol['inputs'].update(pilot_run=str(pilot),pilot_summary=str(summary),
            pilot_artifact_sha256={'protocol.json':sha(pilot/'protocol.json'),'analysis/summary.json':sha(summary)})
    if study=='scale_expansion':
        if confirmation_run is None:raise ValueError('Expansion requires a completed --confirmation-run')
        confirmation=Path(confirmation_run).resolve();summary=confirmation/'analysis/summary.json'
        protocol['inputs'].update(reference_data_dir=str(data_dir),confirmation_run=str(confirmation),
            confirmation_summary=str(summary),confirmation_protocol_sha256=sha(confirmation/'protocol.json'),
            confirmation_freeze_sha256=sha(confirmation/'freeze.json'),
            historical_summary_paths=[str(summary),str(Path(pilot_run).resolve()/'analysis/summary.json')])
        protocol['frozen_sweep']['reference_gray_data_dir']=str(data_dir)
        for key,record in protocol['partitions'].items():
            record['data_dir']=str(data_dir if key=='S0' else run/'data'/key)
    run.mkdir(parents=True);destination=run/'protocol.json'
    destination.write_text(json.dumps(protocol,indent=2,sort_keys=True)+'\n')
    scripts=ROOT/'scripts'/SCRIPTS[study];sys.path.insert(0,str(scripts))
    if study=='scale_expansion':
        partitioner=load_module('prepare_partitions',scripts/'prepare_partitions.py')
        sys.modules['prepare_partitions']=partitioner
        partitioner.prepare(ROOT,run,data_dir,destination)
    builder=load_module('historical_builder',scripts/'builder.py')
    return builder.build(ROOT,run,data_dir,destination)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',choices=list(SCRIPTS),required=True)
    for key in ('run','data-dir','source-run'):parser.add_argument('--'+key,required=True,type=Path)
    parser.add_argument('--pilot-run',type=Path);parser.add_argument('--confirmation-run',type=Path)
    args=parser.parse_args();result=prepare(args.study,args.run,args.data_dir,args.source_run,args.pilot_run,args.confirmation_run)
    print(json.dumps({k:result[k]for k in ('run','jobs','records','trained_models')},indent=2))


if __name__=='__main__':main()
