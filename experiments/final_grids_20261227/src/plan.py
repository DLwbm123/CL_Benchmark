"""Final-model montage. All datasets and method names refer to the frozen benchmark."""
import os,sys
from pathlib import Path as P
sys.path.insert(0,str(P.cwd()/'src'))
from support import *
commons=['sgd','ewc_on','er','dan']
extra={'D':['ted','cauaug'],'C':['mib','ewf'],'O':['clnet']}
methods={j:commons+extra[j]+['joint']for j in extra}
times=dict(D=6,C=3,O=4)
sites={'D':list(range(6)),'O':list(range(4)),'C':[0]}
def lock():
 plan=rd(initial/'state/plan.json')
 assert plan['seeds']==dict(D=4,C=2,O=3,F=5)
 required=[]
 for j in 'DCO':
  t=times[j];i=plan['seeds'][j]
  for k in methods[j]:
   for d in sites[j]:
    q=stem(j,k,t,d)
    if j=='D' and d!=3:
     assert file(j,k,t,i).stat().st_size>0
     required.append((j,k,t,d))
    else:
     record=rd(q.with_suffix('.json'))
     assert record['seed']==i and record['passed'] and record['stage']==t and record['dataset']==d
     assert q.with_suffix('.npz').stat().st_size>0
 assert len(required)==35
 save('state/plan.json',dict(seeds=plan['seeds'],tasks=sites,methods=methods,pending=required,
      purpose='Qualitative comparison of final models on the original tests. Three series, all preceding tasks plus the last. No training or score changes.',
      rule='Use the earlier fixed seed and first illustrative case and plane wherever available. For remaining sites use the nearest multivariate patient to the final group mean. For a second example take a different patient using the next closest score vector. For heart choose a common second case on all seven labels. Select the nearest plane to volume performance among large cross-sections, with at least half of the peak area of each target if feasible. Show all predicted components. Do not tune on test data.',
      metrics='Per-case foreground Dice averaged per site. Whole-heart joint predictions in Class-CL, corresponding organ heads in Organ-CL. Cross-check all against previous results before plotting.',
      budget=dict(guard_bytes=2500000000,initial_bytes=0,expected_peak_bytes=500000000,wall_seconds=3600,max_bytes=50000000000),
      stop='Unmatched score, data error, time or disk limit, or completion of all requested groups. No training, new baselines or changes to the manuscript.'))
if __name__=='__main__':lock()
