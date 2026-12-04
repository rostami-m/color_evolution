#!/usr/bin/env python3
"""Audit generated numerical tables and local manuscript references against results.

This checks the explicit scope below; it is not an automatic review of prose claims.
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, re, subprocess, sys, tempfile
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__)
 root=Path(__file__).resolve().parents[1]
 p.add_argument('--summary',type=Path,default=root/'published_results/scale_mechanism/summary.json.gz')
 p.add_argument('--paper',type=Path,default=root/'paper')
 p.add_argument('--report',type=Path)
 a=p.parse_args();raw=a.summary.read_bytes()
 if a.summary.suffix=='.gz':raw=gzip.decompress(raw)
 s=json.loads(raw); checks=[]
 def check(name,ok):
  if not ok:raise AssertionError(name)
  checks.append(name)
 check('completed 1180 configurations',s['counts']['jobs']==1180)
 check('4480 records',s['counts']['records']==4480 and len(s['per_network'])==4480)
 check('3420 trained and 1060 initialization records',s['counts']['trained_models']==3420 and s['counts']['initialization_controls']==1060)
 check('nine planned families and 120 contrasts',len(s['inference'])==9 and sum(len(f['contrasts']) for f in s['inference'].values())==120)
 ledger=json.loads((a.paper/'generated/table_source_data.json').read_text())
 lookup={(family,c['id']):c for family,f in s['inference'].items() for c in f['contrasts']}
 for row in ledger['contrasts']:
  c=lookup[(row['family'],row['id'])]
  check('exact numerical provenance '+row['family']+'/'+row['id'], all(row[k]==c[k] for k in ('summary','sign_test','terms')))
 with tempfile.TemporaryDirectory() as tmp:
  subprocess.run([sys.executable,str(root/'scripts/build_integrated_tables.py'),'--summary',str(a.summary),'--output',tmp],check=True,capture_output=True,text=True)
  for name in ('primary_effects.tex','planned_contrasts.tex','table_source_data.json'):
   check('deterministic table regeneration '+name,(Path(tmp)/name).read_bytes()==(a.paper/'generated'/name).read_bytes())
 docs=[a.paper/'visionresearch-article.tex',a.paper/'supplementary_material.tex']
 for optional in ('Response.tex','cover_letter_vr.tex'):
  if (a.paper/optional).exists():docs.append(a.paper/optional)
 bib=(a.paper/'references.bib').read_text();keys=re.findall(r'@\w+\s*\{\s*([^,]+),',bib)
 check('unique bibliography keys',len(keys)==len(set(keys)))
 citations=set()
 for path in docs:
  text=path.read_text()
  for match in re.findall(r'\\cite\w*\*?(?:\[[^\]]*\]){0,2}\{([^}]+)\}',text): citations.update(k.strip() for k in match.split(','))
  sources=[text]
  for item in re.findall(r'\\input\{([^}]+)\}',text):
   f=a.paper/(item if item.endswith('.tex') else item+'.tex');check(path.name+' input '+item,f.is_file());sources.append(f.read_text())
  full='\n'.join(sources)
  labels=re.findall(r'\\label\{([^}]+)\}',full)
  check(path.name+' unique labels',len(labels)==len(set(labels)))
  refs=set(re.findall(r'\\(?:eqref|ref|pageref)\{([^}]+)\}',full))
  check(path.name+' resolved source labels',refs<=set(labels))
  for fig in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',full):check(path.name+' figure '+fig,(a.paper/fig).is_file())
 check('all citations defined',citations<=set(keys))
 main=(a.paper/'visionresearch-article.tex').read_text()
 check('current immutable release link','visionresearch-scale-mechanism-20261204' in main)
 check('older release not cited in main','visionresearch-revision-202611' not in main)
 check('original normalized null retained','-0.025' in main and '0.0667' in main)
 check('sequential study history stated','developed sequentially' in main and 'no external preregistration' in main)
 check('functional cone definition matches sum assay',r'R_S(R_L+R_M)<0' in main)
 report={'status':'pass','checks':len(checks),'check_names':checks,'citations':len(citations),
         'scope':'Exact generated-table provenance, deterministic regeneration, cohort counts, source references/citations/figures, and selected stated conventions. Prose and scientific interpretation require independent review.'}
 if a.report:a.report.parent.mkdir(parents=True,exist_ok=True);a.report.write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k!='check_names'},indent=2))
if __name__=='__main__':main()
