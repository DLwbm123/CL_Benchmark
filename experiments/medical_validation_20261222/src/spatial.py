"""Optional training-only slice geometry. No label-based cropping or replay."""
import numpy as np
import torch
from torch.nn import functional as F

def matrices(seed,site,epoch,count,strength):
    if not strength:return None
    rng=np.random.RandomState(8500000+seed*10000+site*100+epoch)
    use=rng.rand(count)<.8
    theta=rng.uniform(-np.pi/18,np.pi/18,count)*use*strength
    inverse_zoom=np.exp(rng.uniform(-np.log(1.25),np.log(1.25),count)*use*strength)
    trans=rng.uniform(-.16,.16,(count,2))*use[:,None]*strength
    c,s=np.cos(theta)*inverse_zoom,np.sin(theta)*inverse_zoom
    arr=np.stack([c,-s,trans[:,0],s,c,trans[:,1]],axis=1)
    return torch.from_numpy(arr.astype(np.float32).reshape(count,2,3))

@torch.no_grad()
def apply_geometry(x,y,theta):
    g=F.affine_grid(theta,x.shape,align_corners=False)
    u=F.grid_sample(x,g,mode='bilinear',padding_mode='reflection',align_corners=False)
    v=F.grid_sample(y[:,None].float(),g,mode='nearest',padding_mode='zeros',align_corners=False)
    return u.contiguous(memory_format=torch.channels_last),v[:,0].long()
