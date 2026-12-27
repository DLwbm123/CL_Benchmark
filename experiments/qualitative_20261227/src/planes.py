"""Export only the chosen registered 2-D arrays to a private cache."""
from pathlib import Path as P
import sys
sys.path.insert(0,str(P.cwd()/'src'))
from support import *
from sample import masks,meta
def plane(j,d,absolute,**kw):
 with h5py.File(source_data(j,d),'r')as h:
  x=np.asarray(h['test_images'][:,:,absolute],np.float32)
  y=np.asarray(h['test_labels'][:,:,absolute],np.uint8)
 return x,y

def export():
 rows=rd('private/sampling.json')
 assert len(rows)==9
 for key,row in rows.items():
  x,y=plane(**row)
  j,d,z=row['j'],row['d'],row['absolute']
  pack={'image':x,'reference':y}
  for k,t in sorted(set(tuple(a)for a in row['groups']+row['extra'])):
   chk=meta(j,k,t,d)
   assert chk['seed']==row['seed']
   tmp=masks(j,k,t,d,z,z+1)[0]
   assert tmp.shape==x.shape==y.shape==(256,256)
   pack[f'{k}_{t}']=tmp
  np.savez_compressed(run/'private'/f'plane-{key}.npz',**pack)
  q=np.where(y>0)
  print(key,'n',len(pack)-2,'box',[(int(u.min()),int(u.max())) for u in q],
    'window',np.percentile(x,[.5,99.5]).round(2).tolist(),'anatomy',np.percentile(x[y>0],[1,50,99]).round(2).tolist())
if __name__=='__main__':export()
