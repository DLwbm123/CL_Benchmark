"""Shared adapters for the two medical approaches."""
from engine import *
from retention_metrics import retention
from components import cauaug_components,ted_components
import copy
from types import MethodType
from torch import nn
from pathlib import Path
from collections import defaultdict
import statistics
REF=[[66.25253678236903,65.9214237090504,28.545446136876524,46.723103879331944,66.5471541704451],[71.75969994160148,65.38866992503976,25.678256834384865,50.48377558457663,66.66443119907026],[73.05858124521627,64.5479567322997,26.126057142815778,46.29673231972661,63.39897570910515],[62.03827697854326,65.55868720527502,28.68853884173741,46.01063457552604,65.43909780193961],[66.90406266787683,65.59688619955338,26.56670399498812,43.33283057354824,66.36473022470612]]
paths=base/'references'
domains=range(6)
grid={'ted':[.001,.01,.1], 'cauaug':[.001,.0001,.01]}
pilot=17
lock=P('state/locked.json')
def scale(x):
    a=x.amin((2,3),keepdim=True)
    return (x-a)/(x.amax((2,3),keepdim=True)-a).clamp_min(1e-12)
def ck(x,rand=None):
    if rand is None:rand=lambda *size:torch.rand(size,device=x.device)
    for a,b,k in [(1,32,3),(32,32,1),(32,32,3),(32,1,1)]:
        w=rand(b,a,k,k).contiguous(memory_format=torch.channels_last)
        x=F.leaky_relu(F.conv2d(x,w,rand(b),padding=k//2))
    lo=x.amin()
    return (x-lo)/(x.amax()-lo).clamp_min(1e-12)
def ft(x,archive):
    idx=torch.randint(len(archive[0]),(1,),device=x.device)
    mag,std,mean=[torch.index_select(v,0,idx) for v in archive]
    z=torch.fft.ifft2(mag*torch.exp(1j*torch.angle(torch.fft.fft2(x)))).real
    return (z-z.mean((2,3),keepdim=True))/z.std((2,3),keepdim=True).clamp_min(1e-8)*(std*10.)+mean*10.
def akt(p,q):
    # Upstream broadcasts [B,H,W] over [B,1,H,W]. Preserve the sum without a B^2 allocation.
    label=q.argmax(1,keepdim=True)
    wrong=(p.argmax(1,keepdim=True)!=label).float()
    uncertainty=(1-(p*q).sum(1)).detach().sum(0)
    return -(uncertainty*wrong*(torch.where(label.bool(),p[:,1:2],p[:,0:1])+1.e-5).log()).sum()/(wrong.sum()+1.)
def kd(logits,target,width):
    return -(target*logits.log_softmax(1)).sum(-1 if width else 1).mean()
def probs(z):return z.softmax(1).clamp(1e-8,1-1e-8)
def agent():
    _,C=cauaug_components(paths/'20261109_focus_cauaug/CauAug_DCMIS')
    z=C()
    z.get_inputs_targets=MethodType(lambda _s,b:b,z)
    for k in ['magnitude','phase','std','mean']:setattr(z,k+'_dataset',[])
    return z
def archive(z,x,seed,k):
    ids=permutation(seed,k,888,len(x))
    batches=((x[torch.as_tensor(ids[j:j+8],device=x.device)],None) for j in range(0,len(x),8))
    z.domain_knowledge_archive(batches,dict(batch_size=8,input_dim_c=1,input_dim_hw=256),dataset_index=k+1,out_path=None)
    v=[torch.stack(getattr(z,key+'_dataset')) for key in ('magnitude','std','mean')]
    assert all(torch.isfinite(a).all() for a in v)
    return v
def forward(net,x):
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        return net(x).float()
