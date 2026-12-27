"""Triangulate all seven hard labels on the common model grid. No component removal."""
from pathlib import Path as P
import numpy as np
import os,sys,json,io,math
from scipy import sparse
from skimage.measure import marching_cubes
from PIL import Image
from functools import lru_cache
COLORS=['#60DB86','#35DDD7','#FF647B','#FF9949','#56A9FF','#FFE254','#E28BFA']
STRUCT=['MYO','LA','LV','RA','RV','AA','PA']
NAMES=['Reference','Sequential','Online EWC','ER','GEM','GPM','DAN','MiB','EWF','Joint']
KEYS=['reference','sgd','ewc_on','er','gem','gpm','dan','mib','ewf','joint']
folder=P('private')
def triangulate(m):
 # Slice, row, column -> horizontal, posterior, superior.
 pad=np.pad(m,1,mode='constant')
 v,f,orig,_=marching_cubes(pad,level=.5,method='lewiner',allow_degenerate=False,gradient_direction='descent')
 v-=1.
 v=(v[:,[1,2,0]]-np.array([127.5,127.5,74.5],np.float32))*np.array([1.,-1.,1.],np.float32)
 orig=orig[:,[1,2,0]]*np.array([1.,-1.,1.],np.float32)
 assert np.isfinite(v).all()
 # Keep every original vertex and triangle. Interpolate and average normals only.
 f=np.ascontiguousarray(f,dtype=np.int32)
 a,b,c=v[f[:,0]],v[f[:,1]],v[f[:,2]]
 cross=np.cross(b-a,c-a)
 if np.einsum('ij,ij->',orig[f[:,0]],cross)<0:
  f=f[:,[0,2,1]].copy();cross*=-1
 ne=len(v)
 normal=np.zeros_like(v)
 for d in range(3):
  for l in range(3):
   normal[:,d]+=np.bincount(f[:,l],weights=cross[:,d],minlength=ne)
 rows=f.ravel()
 cols=f[:,[1,2,0]].ravel()
 adj=sparse.csr_matrix((np.ones(len(rows),np.float32),(rows,cols)),shape=(ne,ne))
 adj=adj+adj.T
 w=np.maximum(1,np.asarray(adj.sum(axis=1)))
 for _ in range(4):
  normal=.33*normal+.67*adj.dot(normal)/w
 norm=np.linalg.norm(normal,axis=1)
 normal[norm<1.e-6]=orig[norm<1.e-6]
 normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1.e-8)
 assert np.isfinite(normal).all()
 return np.ascontiguousarray(v,'f'),np.ascontiguousarray(normal,'f'),np.ascontiguousarray(f,'i')
def prepare():
 out=folder/'meshes';out.mkdir(exist_ok=True)
 measures={}
 with np.load(folder/'volumes.npz',allow_pickle=False)as z:
  assert list(z.files)==KEYS
  for k in KEYS:
   a=z[k]
   assert a.shape==(150,256,256) and a.dtype==np.uint8
   labels=[]
   for l in range(1,8):
    if not (a==l).any():continue
    v,n,f=triangulate(a==l)
    np.savez(out/(k+'_'+str(l)+'.npz'),v=v,n=n,f=f)
    labels.append([int(l),len(v),len(f)])
   measures[k]=labels
   print(k,len(labels),sum(x[-1]for x in labels),flush=True)
 (folder/'meshes.json').write_text(json.dumps(measures))
if __name__=='__main__':prepare()
