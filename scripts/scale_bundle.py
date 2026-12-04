#!/usr/bin/env python3
"""Verify, inspect and reanalyze published scale results without training/data."""
import argparse
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COHORTS = ('scale_pilot','scale_confirmation','scale_expansion','scale_mechanism')


def digest(value):
    return hashlib.sha256(value).hexdigest()


def verify(root=ROOT):
    root=Path(root)
    manifest=json.loads((root/'provenance/scale_release_bundle.json').read_text())
    for record in manifest['files']:
        path=root/record['path']; raw=path.read_bytes()
        if digest(raw)!=record['sha256']:
            raise ValueError(f'Published file changed: {record["path"]}')
        content=gzip.decompress(raw) if path.suffix=='.gz' else raw
        if digest(content)!=record['uncompressed_sha256']:
            raise ValueError(f'Uncompressed content changed: {record["path"]}')
    return dict(status='passed',files=len(manifest['files']))


def load_summary(cohort='scale_mechanism', root=ROOT):
    if cohort not in COHORTS:
        raise ValueError('Unknown cohort')
    root=Path(root); name=f'published_results/{cohort}/summary.json.gz'
    manifest=json.loads((root/'provenance/scale_release_bundle.json').read_text())
    record=next(r for r in manifest['files'] if r['path']==name)
    raw=(root/name).read_bytes()
    if digest(raw)!=record['sha256']:
        raise ValueError(f'Published summary checksum mismatch: {cohort}')
    content=gzip.decompress(raw)
    if digest(content)!=record['uncompressed_sha256']:
        raise ValueError('Decompressed summary checksum mismatch')
    return json.loads(content)


def recheck(summary):
    """Recompute the declared 120 tests from published per-seed measurements."""
    path=ROOT/'scripts/scale_mechanism/analyze.py'
    spec=importlib.util.spec_from_file_location('scale_result_analysis',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    result=module.infer(summary['measurements'],summary['analysis_plan'])
    if result!=summary['inference']:
        raise ValueError('Recomputed declared inference differs from published values')
    return dict(status='passed',families=len(result),contrasts=sum(len(f['contrasts']) for f in result.values()),
                note='Exact reanalysis of stored per-seed measurements; no new training or exclusions.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--recheck',action='store_true')
    parser.add_argument('--cohort',choices=COHORTS,default='scale_mechanism')
    parser.add_argument('--export',type=Path,help='Write decompressed summary to a NEW path')
    args=parser.parse_args()
    if args.verify:
        print(json.dumps(verify(),indent=2))
    if args.recheck or args.export or not args.verify:
        summary=load_summary(args.cohort)
        print(json.dumps(dict(study=summary['study'],status=summary['status'],
            counts=summary.get('counts',dict(configurations=summary.get('configurations'),records=summary.get('records')))),indent=2))
        if args.recheck:
            if args.cohort!='scale_mechanism':parser.error('--recheck is the complete-study declared family')
            print(json.dumps(recheck(summary),indent=2))
        if args.export:
            args.export.parent.mkdir(parents=True,exist_ok=True)
            with args.export.open('x') as stream:
                json.dump(summary,stream,allow_nan=False)
                stream.write('\n')


if __name__=='__main__':main()
