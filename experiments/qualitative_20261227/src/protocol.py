from pathlib import Path as P
import sys,os,re,json,subprocess as sp,time
base=P(os.environ['ROOT_PATH']).resolve()
e=base/'experiments'
prior=P(os.environ.get('RESULTS_ROOT',base.parent/'results'))
run=P.cwd().resolve()
def rd(p):return json.loads(P(p).read_text())
def save(p,z):
 p=P(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(z,allow_nan=False,indent=1)+'\n');tmp.replace(p)
import gc
from argparse import Namespace
from importlib import import_module
import itertools as it
from collections import defaultdict
def specs():
 u=defaultdict(set)
 for k in ('sgd','ted','cauaug'):
  for t in [4,6]:u['D',k,t].add('A')
 for k in ('sgd','ewf','mib'):
  for t in [2,3]:u['C',k,t].add('B')
 for k in ('sgd','er','dan'):
  for t in [1,4]:u['O',k,t].add('C1')
  for t in [3,4]:u['O',k,t].add('C2')
 for j,t,q in [('D',6,'ted'),('C',3,'mib'),('O',4,'clnet')]:
  for k in ['sgd','ewc_on','er','gem','gpm','dan',q,'joint']:u[j,k,t].add('S3')
 for t in range(2,7):u['F','sam',t].add('8c')
 return u
def file(j,k,t,i):
 if k=='sam':return (e/f'20261201/extensions/s{i}_D6' if t<=2 else e/f'20261214_02/weights/d{i}')/f's{t:02d}.pt'
 if k in ('ted','cauaug'):return e/f'20261225_01/weights/{k}_{int(k=="ted")}_{i}_{t-1}.pt'
 if k=='joint' and j=='D':return e/f'20261223_01/weights/{i}_last.pt'
 if k=='joint' and j=='C':return e/f'20261214_01/weights/replica_{i}.pt'
 if k=='ewf':return e/f'20261026/runs/ewf_s{i}/checkpoints/T{t-1}_latest.pth'
 if k=='clnet':return e/f'20261102_clnet_organ_s{i}/checkpoints/T{t-1}_latest.pth'
 if k=='gpm' and j=='C':return e/f'20261213_01/variants/O_{i}/s{t}.pt'
 tag=('ml-' if j=='C' and k in ['er','gem'] else '')+f'{i:03d}'
 root={'D':'seq-prostate','O':'seq-taskincre','C':'seq-mmwhs'}[j]
 return prior/root/k/tag/f'T{t-1}_latest.pth'
from statistics import mean,stdev
indices=range(1,6)
vectors={j:[[] for _ in indices] for j in 'DCOF'}
c17=e/'20261217_01/private';finals={}
def values(j,k,i):
 if j=='C':
  if k=='joint':return rd(e/f'20261214_01/private/counts_{i}.json')['whole']['fg']
  f=rd(c17/f'{k}_{i}.json')
  assert f['check']
  return mean(f['matched' if k=='dan' else 'sc']['fg'])
 if j=='D' and k in ['ted','cauaug']:
  z=rd(e/f'20261225_01/results/{k}_{i}.test.json')
  assert z['config']['fg']==8 and z['seed']==i and z['updates']==42750
  return z['values']['slice']['final']
 if j=='D' and k=='joint':
  z=rd(e/f'20261223_01/results/{i}_last.json');assert z['mode']=='last' and z['epoch']==150
  return z['A_Dice']
 name='domain' if j=='D' else 'organ'
 return mean(a[0] for a in rd(c17/f'{name}_{k}_{i}.json')['data'])
for j,k,t in specs():
 if j=='F' or t!={'D':6,'C':3,'O':4}[j]:continue
 a=[values(j,k,i)for i in indices];finals.setdefault(j,{})[k]=[mean(a),stdev(a)]
regions={}
def avg(p):return mean(200*t/(pred+gt) for t,pred,gt,n in p)
for k in ('sgd','ted','cauaug'):
 v=[]
 for i in indices:
  if k=='sgd': 
   u=avg(rd(e/f'20261218_01/local/domain_sgd_{i}_3.json')['3'])
   v.append([u,rd(c17/f'domain_sgd_{i}.json')['data'][3][0]])
  else:
   mat=rd(e/f'20261225_01/results/{k}_{i}.test.json')['values']['slice']['matrix']
   v.append([mat[3][3],mat[5][3]])
 for seed,z in enumerate(v):vectors['D'][seed]+=z
 regions['D_'+k]=list(map(mean,zip(*v)))
for k in ('sgd','ewf','mib'):
 v=[rd(c17/f'{k}_{i}.json') for i in indices]
 for seed,z in enumerate(v):vectors['C'][seed]+=[mean(mean(row[3:5]) for row in z['v'+str(t)])for t in (2,3)]
 regions['C_'+k]=[mean(mean(mean(r[3:5]) for r in z['v'+str(t)]) for z in v) for t in (2,3)]
for k,h in [('sgd',0),('er',2),('dan',3)]:
 a=[rd(e/f'20261212_routing/r{h}_{i}.json')['stages'] for i in indices]
 for pos in [0,2]:
  for seed,z in enumerate(a):vectors['O'][seed]+=[100*z[t]['oracle']['dice'][pos]for t in (pos,3)]
  regions[f'O{pos+1}_{k}']=[mean(100*z[t]['oracle']['dice'][pos] for z in a)for t in (pos,3)]
for i in indices:assert len(rd(e/f'20261214_02/private/d{i}.json')['2'][1]['blocks'])==8
regions['F_sam']=[mean(100*rd(e/f'20261214_02/private/d{i}.json')[str(stage)][1]['score'] for i in indices) for stage in range(2,7)]
for i in indices:vectors['F'][i-1]=[100*rd(e/f'20261214_02/private/d{i}.json')[str(stage)][1]['score'] for stage in range(2,7)]
def deviation(v):
 m=list(map(mean,zip(*v)))
 return [mean((x-y)**2 for x,y in zip(q,m))**.5 for q in v]
distance={j:deviation(a)for j,a in vectors.items()}
seeds={j:min(indices,key=lambda i:a[i-1]) for j,a in distance.items()}
report=dict(finals=finals,regions=regions,distance=distance,seeds=seeds,vectors=vectors)

protocol=dict(
 scope="Frozen checkpoint inference only. Same test cases, full split per displayed site, foreground case Dice. No training, parameter changes, model or threshold selection.",
 seeds=seeds, groups=[dict(setting=j,method=k,stage=t,panels=sorted(v)) for (j,k,t),v in specs().items()],
 rule="In each experiment minimize the RMS distance to the five-seed mean vector of the displayed stage scores. Use one common seed per experiment. For each target choose the patient nearest to the mean trajectory of the illustrated methods, then the slice nearest that patient's volumetric scores among slices retaining at least half the maximum area of each target. If the intersection is empty select the largest minimum relative area. For supplement-only tasks use all final comparators. Reuse the same cases and planes across panels. No removal of empty predictions or per-method tuning.",
 targets="UCL prostate at steps 4 and 6. Whole heart test at 2 and 3, right atrium and ventricle. Left atrium at 1 and 4, liver at 3 and 4. Other organs at 4. SAM cumulative expansion at Site B, stages 2 through 6. Final comparisons at every selected setting.",
 checks="Compare held-out volume scores against archived scores before accepting outputs. Use the original split, model, pre-processing and head choice. Exceptions must be recorded.",
 budget=dict(original_bytes=0,estimated_peak_bytes=1500000000,guard_bytes=4500000000,absolute_limit_bytes=50000000000,wall_seconds=8*3600),
 stop="Stop when the listed stages have been checked, on invalid data, or at the shared time or size limit. No training or independent reruns.")
save('state/plan.json',protocol)
save('reports/archive.json',report)
