"""Dispatch with a predicted head. No test identity is passed to the router."""
import time
import torch
import numpy as np
from compact import image_only,interior
from loader import encode
@torch.no_grad()
def predict(segmenter,m,volume,head):
    if m=='O2':
        segmenter.head.select(head)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return torch.cat([segmenter(v)[:,0]>0 for v in volume.split(8)])
    def forward(x):
        if m=='dan':return segmenter.logits(segmenter.features(x[:,None],head),head)
        return segmenter(x[:,None],head)
    return torch.cat([forward(v).argmax(1).bool() for v in volume.split(24)])

@torch.no_grad()
def descriptor(net,m,volume,name):
    if name=='fixed':
        rows=[encode(net,m,v).float().mean((-1,-2)) for v in volume.split(32)]
    elif name=='compact':
        rows=[interior(net,m,v) for v in volume.split(24)]
    elif name=='input':
        rows=[image_only(v) for v in volume.split(24)]
    else:raise KeyError(name)
    return torch.cat(rows).cpu().numpy().astype('float64').mean(0)

def select(means,z):
    M=np.array(means)
    norm=np.maximum(np.linalg.norm(M,axis=1),1.e-12)
    return int(np.argmax((M@z)/(norm*max(np.linalg.norm(z),1.e-12))))

def dispatch(net,first,m,volume,route,centers):
    z=descriptor(first,m,volume,route)
    predicted=select(centers,z)
    return predicted,predict(net,m,volume,predicted)

def semantic(mask,actual,y):
    # A different foreground channel cannot overlap the target.
    return mask if actual else torch.zeros_like(y,dtype=torch.bool)

def overlap(pred,truth):
    total=int(truth.sum())
    assert total>0
    return 2*int((truth&pred).sum())/(total+int(pred.sum()))

def direct_checks(net,first,m,held,kind,centers,expected):
    results=[]
    errors=0
    i=0
    for k,(x,y,blocks) in enumerate(held):
        values=[]
        for l,r in blocks:
            winner,mask=dispatch(net,first,m,x[l:r],kind,centers)
            errors+=int(winner!=expected[i])
            truth=y[l:r].bool()
            values.append(overlap(semantic(mask,winner==k,truth),truth))
            i+=1
        results.append(float(np.mean(values)))
    assert errors==0,(kind,m,errors)
    return results,i

def benchmark_latency(net,first,m,centers,held,seed):
    # Rotate the order between repetitions to mitigate clock and load variation.
    # Inputs already on the GPU, clock includes CPU reduction, head selection
    # and segmentation until the mask is ready. Labels are not scored here.
    paths=['oracle','fixed','compact','input']
    def invoke(key,k,x):
        if key=='oracle':return predict(net,m,x,k)
        return dispatch(net,first,m,x,key,centers[key])[1]
    times={key:[] for key in paths}
    volumes=[x[blocks[0][0]:blocks[0][1]] for x,_,blocks in held]
    counts=[len(v) for v in volumes]
    for key in paths:
        invoke(key,0,volumes[0])
    torch.cuda.synchronize()
    for rep in range(3):
        elapsed={key:0. for key in paths}
        for k,x in enumerate(volumes):
            n=(k+rep+seed)%len(paths)
            for key in paths[n:]+paths[:n]:
                torch.cuda.synchronize()
                start=time.perf_counter()
                pred=invoke(key,k,x)
                torch.cuda.synchronize()
                elapsed[key]+=time.perf_counter()-start
                assert pred.shape==x.shape
                del pred
        for key in paths:times[key].append(elapsed[key]*1000/sum(counts))
    return dict(ms_per_slice={k:float(np.median(v)) for k,v in times.items()},
                ms_per_case={k:float(np.median(v)*sum(counts)/len(counts)) for k,v in times.items()},
                validation_cases=len(volumes),slices=sum(counts),repetitions=3)
