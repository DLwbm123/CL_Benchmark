"""Frozen early features and an input-only spatial baseline with the same head rules."""
import time,json
import torch
import numpy as np
import torch.nn.functional as F
from loader import out,checkpoint_dir,build,methods,data,scores
from metrics import distances,evaluate,summary

def stem(net,m):
    if m=='O2':
        return (net.encoder.patch_embed,)
    backbone=net.backbone if m=='cit_organ' else net
    return backbone.conv1,backbone.bn1

def gray(x):
    lo,hi=x.amin((2,3),keepdim=True),x.amax((2,3),keepdim=True)
    return (x-lo)/(hi-lo).clamp_min(1e-6)

def interior(net,m,slices):
    x=slices[:,None]
    modules=stem(net,m)
    if m=='O2':
        z=(255*gray(x).expand(-1,3,-1,-1)-net.mean)/net.std
        h=modules[0](z).permute(0,3,1,2)
    else:
        h=F.relu(modules[1](modules[0](x)))
    h=h-h.mean((-1,-2),keepdim=True)
    energy=h.square().mean(1,keepdim=True).sqrt()
    pooled=F.avg_pool2d(energy,kernel_size=energy.shape[-1]//16)
    return F.normalize(pooled.flatten(1),dim=1)

def image_only(slices):
    return F.avg_pool2d(gray(slices[:,None]),16).flatten(1)

@torch.no_grad()
def both(net,m,batch):
    x,_,blocks=batch
    def convert(seq):
        y=torch.cat(seq).cpu().numpy().astype(np.float64)
        assert y.shape==(len(x),256) and np.isfinite(y).all()
        return np.stack([y[a:z].mean(0) for a,z in blocks])
    return {'compact':convert([interior(net,m,z) for z in x.split(24)]),
            'input':convert([image_only(z) for z in x.split(24)])}

def byte_counts(net,m):
    # Tensor storage; this is distinct from the peak working memory.
    def size(modules):
        unique={id(v):v for layer in modules for v in list(layer.parameters())+list(layer.buffers())}
        return int(sum(v.numel()*v.element_size() for v in unique.values()))
    if m=='O2':
        full=size([net.encoder])
        support=int(sum(x.numel()*x.element_size() for x in net.encoder.parameters() if x.requires_grad))
    else:
        b=net.backbone if m=='cit_organ' else net
        full=size([b.conv1,b.bn1,b.conv2,b.residual_conv_1,b.residual_conv_2,b.bridge])
        support=0 if m=='dan' else full
    early=size(stem(net,m))
    return dict(full_tensor_bytes=full,first_weights_extra_bytes=support,
                early_tensor_bytes=early,early_extra_bytes=0 if m in ('dan','O2') else early,
                means_bytes=4*256*8,scatter_bytes=256*256*8,pooled_df_bytes=8)

def validation_compact(idx,seed):
    m=methods[idx]
    p=checkpoint_dir(m,seed)
    names=('compact','input')
    stats={s:([],0,0) for s in names}
    first=build(m,p,0)
    memory=byte_counts(first,m)
    reference=json.loads((out/'valid'/f'r{idx}_{seed}.json').read_text())
    assert (m,seed)==(reference['method'],reference['seed'])
    cases=[];rows=[]
    for t in range(4):
        current=both(first,m,data.__wrapped__(t,'train'))
        assert len(current['compact'])==[25,7,17,45][t]
        cases.append(both(first,m,data(t,'val')))
        counts=[len(q['compact']) for q in cases]
        assert counts==[5,2,4,20][:t+1]
        dist={}
        for name in names:
            score,stats[name]=distances(current[name],[z[name] for z in cases],stats[name])
            for metric,S in score.items():
                dist[name+'_'+metric]=S
        # Where the whole organ is correct or the whole organ is missed, its
        # oracle mean is sufficient. Recompute exact per-case scores for mixed hits.
        ref=reference['stages'][t]['oracle']['dice']
        predicted=[v.argmin(1) for v in dist.values()]
        fg=[]; net=None
        for k,(lo,hi) in enumerate(zip(np.cumsum([0]+counts[:-1]),np.cumsum(counts))):
            if any(0<(v[lo:hi]==k).sum()<hi-lo for v in predicted):
                if net is None:net=build(m,p,t)
                values=scores(net,m,k,data(k,'val'))[0]
                assert abs(values.mean()-ref[k])<=1e-6
                fg.append(values)
            else:
                fg.append(np.full(counts[k],ref[k]))
        row=evaluate(t,dist,counts,fg)
        row.update(stage=t+1)
        rows.append(row)
        print('stage',idx,seed,t+1,time.time(),flush=True)
        del net
    return dict(method=m,seed=seed,stages=rows,memory=memory,summary=summary(rows,['oracle',*dist]))
