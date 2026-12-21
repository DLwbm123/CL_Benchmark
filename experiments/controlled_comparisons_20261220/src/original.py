import numpy as np
import cv2,nibabel as nib
from pathlib import Path as P
def raw_summary(root):
 cv2.setNumThreads(1)
 out={}
 for folder in sorted(root.iterdir()):
  if not folder.is_dir() or folder.name.startswith('.'):continue
  result=[]
  for f in sorted(folder.glob('*.nii.gz')):
   if f.name.startswith('.') or 'segmentation' not in f.name.lower():continue
   a=np.asanyarray(nib.load(f).dataobj)
   assert a.shape[:2]==(384,384),a.shape
   a=a.astype('float32');a[a==2]=1
   assert ((a==0)|(a==1)).all()
   b=np.stack([cv2.resize(z,(256,256),interpolation=cv2.INTER_LINEAR) for z in a.transpose(2,0,1)])
   nn=np.stack([cv2.resize(z,(256,256),interpolation=cv2.INTER_NEAREST_EXACT) for z in a.transpose(2,0,1)])
   assert np.array_equal(b>.5,nn) and not (b==.5).any()
   result.append([len(b),int((b==1).sum()),int(nn.sum()),int(b.sum(dtype=np.float64)*16)])
  out[folder.name]=result
 return out
