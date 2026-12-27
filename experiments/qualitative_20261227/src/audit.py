"""Verify the requested image/stage set against the locked results."""
import sys
from pathlib import Path as P
sys.path.insert(0,str(P.cwd()/'src'))
from support import *
from sample import meta
def verify():
 plan=rd('state/plan.json')
 assert {(v['setting'],v['method'],v['stage'])for v in plan['groups']}==set(specs())
 scanned=[]
 for j,k,t in specs():
  for d in data_indices(j,t):
   chk=meta(j,k,t,d)
   assert chk['seed']==plan['seeds'][j] and chk['max_error_pp']<=1.e-5
   assert stem(j,k,t,d).with_suffix('.npz').stat().st_size>0
   scanned.append({key:x for key,x in chk.items() if key!='volumes'})
 assert len(scanned)==len(list(P('private').glob('[DOCF]_*.npz')))
 def block(rows):
  return dict(comparisons=len(rows),stages=len({(v['group'],v['method'],v['stage']) for v in rows}),
              slice_predictions=sum(v['slices'] for v in rows),case_predictions=sum(v['cases'] for v in rows),
              max_abs_difference_pp=max(v['max_error_pp']for v in rows))
 totals=block(scanned)
 totals['settings']={j:block([z for z in scanned if z['group']==j]) for j in 'DCOF'}
 totals['seeds']=plan['seeds']
 print(json.dumps(totals))
 save('reports/verification.json',totals)
 save('reports/aggregate.json',scanned)
if __name__=='__main__':verify()
