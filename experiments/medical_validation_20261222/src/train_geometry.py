import os,numpy as np,h5py
from pathlib import Path
for name in ['BIDMC','HK','ISBI','UCL','ISBI_1.5','I2CVB']:
    with h5py.File(Path(os.environ['ROOT_PATH'])/'data/Domain_Prostate'/(name+'.h5'),'r') as f:
        orig=f['train_labels'][...]
        mask=orig.astype('uint8').astype(bool)
        area=mask.sum(axis=(0,1))
        ids=np.flatnonzero(area>0)
        axes=[(mask.sum(axis=j)*np.arange(256,dtype=float)[:,None]).sum(axis=0)[ids]/area[ids]/256 for j in (0,1)]
        print(name,len(ids),len(area),round(100*mask.mean(),2), np.round(np.percentile(np.sqrt(area[ids]),[25,50,75]),1).tolist(),[(round(100*x.mean(),1),round(100*x.std(),1)) for x in axes])
