"""Predeclared, deterministic sampling of a patient and a plane per target."""
import sys
from pathlib import Path as P
sys.path.insert(0,str(P.cwd()/'src'))
from support import *
def design():
 rows={}
 for key,j,d,names,times,labels in [
  ('D','D',3,('sgd','cauaug','ted'),(4,6),(1,)),
  ('C','C',0,('sgd','ewf','mib'),(2,3),(4,5)),
  ('O1','O',0,('sgd','er','dan'),(1,4),(1,)),
  ('O3','O',2,('sgd','er','dan'),(3,4),(1,)),
  ('O2','O',1,(),(4,),(1,)),
  ('O4','O',3,(),(4,),(1,)),
  ('F','F',1,('sam',),(2,3,4,5,6),(1,))]:
  supp=[] if j=='F' else [(k,times[-1]) for k in ('sgd','ewc_on','er','gem','gpm','dan',dict(D='ted',C='mib',O='clnet')[j],'joint')]
  groups=[(k,t) for k in names for t in times] or supp
  rows[key]=dict(j=j,d=d,labels=labels,groups=groups,extra=supp)
 return rows
def meta(j,k,t,d):
 a=rd(stem(j,k,t,d).with_suffix('.json'))
 assert a['passed'] and [a['group'],a['method'],a['stage'],a['dataset']]==[j,k,t,d]
 return a
def masks(j,k,t,d,lo,hi):
 with np.load(stem(j,k,t,d).with_suffix('.npz'),allow_pickle=False)as m:
  return m['pred'][lo:hi].copy()
def pick(row,idx=None):
 j,d=row['j'],row['d']
 groups=row['groups'];labels=row['labels']
 a=np.stack([dice(np.asarray(meta(j,k,t,d)['volumes']))[:,np.array(labels)-1].mean(1)for k,t in groups],axis=1)
 mean=a.mean(0)
 rms=np.mean((a-mean)**2,axis=1)**.5
 patient=int(np.argmin(rms))if idx is None else idx
 _,y,ends=read_test(j,d,False)
 assert len(ends)==len(a)
 lo,hi=([0]+ends)[patient],ends[patient]
 y=y[lo:hi].copy()
 area=np.stack([(y==l).sum((1,2))for l in labels],axis=1)
 assert (area.max(axis=0)>0).all()
 frac=(area/area.max(axis=0)).min(1)
 candidates=frac>=.5 if max(frac)>=.5 else frac==max(frac)
 slices=[]
 for k,t in groups:
  p=masks(j,k,t,d,lo,hi)
  scores=counts(p,y,list(range(1,len(p)+1)),labels)
  np.testing.assert_allclose(dice(scores.sum(0)).mean(),a[patient,len(slices)],atol=1e-7,rtol=0)
  slices.append(dice(scores).mean(1))
 vals=np.stack(slices,1)
 gap=np.mean((vals-a[patient])**2,axis=1)**.5
 order=np.argsort(np.where(candidates,gap,np.inf),kind='stable')
 z=int(order[0])
 assert candidates[z] and (area[z]>0).all()
 return dict(**row,seed=rd('state/plan.json')['seeds'][j],case=patient,plane=z,absolute=lo+z,
             count=len(y),candidates=int(candidates.sum()),area=area[z].tolist(),min_fraction=float(frac[z]),
             score=mean.tolist(),volume=a[patient].tolist(),slice=vals[z].tolist(),patient_rms=float(rms[patient]),slice_rms=float(gap[z]))
def prepare():
 rows=design()
 out={}
 for key,row in rows.items():
  if any(not stem(row['j'],k,t,row['d']).with_suffix('.json').exists()for k,t in row['groups']):continue
  out[key]=pick(row)
  if key=='C':
   vessels=dict(row,groups=row['extra'],labels=(6,7))
   if all(stem('C',k,t,0).with_suffix('.json').exists() for k,t in vessels['groups']):
    out['CV']=pick(vessels,out['C']['case'])
    out['CL']=pick(dict(row,groups=row['extra'],labels=(1,2,3)),out['C']['case'])
 for name,v in out.items():
  print(name,v['candidates'],round(v['min_fraction'],2),v['area'],'3D',np.round(v['volume'],1).tolist(),'2D',np.round(v['slice'],1).tolist())
 save('private/sampling.json',out)
if __name__=='__main__':prepare()
