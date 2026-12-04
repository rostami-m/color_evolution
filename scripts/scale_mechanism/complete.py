#!/usr/bin/env python3
"""Run the complete-study audit, probes, prediction audit and analysis in order."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--wait',action='store_true',help='Wait for a running queue; fail if a job fails')
    args=parser.parse_args();run=args.run.resolve();runtime=Path(__file__).resolve().parents[2]
    while True:
        path=run/'queue/status.json'
        state=json.loads(path.read_text()) if path.exists() else {'jobs':{}}
        jobs=list(state['jobs'].values())
        if any(x['status']=='failed'for x in jobs):raise RuntimeError('Training failure; inspect queue before analysis')
        if len(jobs)==1180 and all(x['status']=='completed'for x in jobs):break
        if not args.wait:raise RuntimeError('The complete 1,180-job queue is not finished')
        time.sleep(10)
    scripts=runtime/'scripts/scale_mechanism'
    commands=[['audit.py','--run',str(run),'--runtime',str(runtime)],
              ['probes.py','--run',str(run),'--runtime',str(runtime),'--output',str(run/'probes')],
              ['regression_prediction_audit.py','--run',str(run),'--runtime',str(runtime),'--output',str(run/'regression_prediction_audit.json')],
              ['analyze.py','--run',str(run),'--output',str(run/'analysis')]]
    env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',
             VECLIB_MAXIMUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
    # Existing stage outputs refuse overwrite. Resume a completed stage explicitly
    # after inspecting its audit, rather than silently accepting a partial directory.
    for name,*options in commands:
        subprocess.run([sys.executable,str(scripts/name),*options],cwd=runtime,env=env,check=True)
    print('Complete study audited and analyzed:',run/'analysis')


if __name__=='__main__':main()
