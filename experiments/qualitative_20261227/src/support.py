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
import h5py,numpy as np
def source_data(j,d):
 folder,items={'D':('Domain_Prostate',['BIDMC','HK','ISBI','UCL','ISBI_1.5','I2CVB']),
               'F':('Domain_Prostate',['ISBI','ISBI_1.5','I2CVB','UCL','BIDMC','HK']),
               'O':('Task_incre',['UtahI','UCL','Lits','brain']),
               'C':('MMWHS',['whole_heart_test'])}[j]
 return base/'data'/folder/(items[d]+'.h5')
def read_test(j,d,images=True):
 with h5py.File(source_data(j,d),'r') as f:
  ends=(f['patient_info_test'][:].astype(np.int64)+1).tolist()
  x=np.ascontiguousarray(f['test_images'][...].transpose(2,0,1),dtype=np.float32) if images else None
  v=f['test_labels'][...].transpose(2,0,1)
 assert np.isfinite(v).all() and v.min()>=0 and v.max()<=(7 if j=='C' else 1)
 y=np.ascontiguousarray(v,dtype=np.uint8)
 assert y.shape==(ends[-1],256,256) and min(np.diff([0]+ends))>0
 assert x is None or (x.shape==y.shape and np.isfinite(x).all())
 return x,y,ends
def data_indices(j,t):
 if j=='O':return [0,1,2,3] if t==4 else [t-1]
 return [{'D':3,'C':0,'F':1}[j]]
def stem(j,k,t,d):
 return run/'private'/f'{j}_{k}_{t}_{d}'
def counts(p,y,ends,classes):
 assert p.shape==y.shape
 a=[]
 for l in classes:
  xx=p==l;yy=y==l
  n=np.stack([(xx&yy).sum((1,2)),xx.sum((1,2)),yy.sum((1,2))],axis=1)
  a.append(np.add.reduceat(n,[0]+ends[:-1],axis=0))
 return np.stack(a,axis=1)
def dice(a):
 den=a[...,1]+a[...,2]
 return 200.*a[...,0]/np.maximum(1,den)
