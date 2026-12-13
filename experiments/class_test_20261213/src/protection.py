"""Convolution and output protection, including controlled alternatives to the project basis."""
from core import torch, np, P
from projector import moment, update, filters
from paired_train import load_task, order
from torch.nn import functional as F
from validation_only import frozen
from search_spec import OPTIONS

def modules(net):
    out=[v for v in net.modules() if isinstance(v,torch.nn.Conv2d)]
    assert len(out)==20 and all(m.weight is w for m,w in zip(out[:-1],filters(net)))
    assert out[-1] is net.last and tuple(net.last.weight.shape)==(8,32,1,1)
    return out
def configure(net,opt):
    net.train()
    for m in net.modules():
        if isinstance(m,torch.nn.BatchNorm2d):
            assert m.track_running_stats
            m.weight.requires_grad_(opt.bn_affine)
            m.bias.requires_grad_(opt.bn_affine)
    return [q for q in net.parameters() if q.requires_grad]
def columns(x,conv):
    if conv.kernel_size==(1,1):
        return x.permute(1,0,2,3).contiguous().flatten(1).double()
    return F.unfold(x.float(),conv.kernel_size,conv.dilation,conv.padding,conv.stride).transpose(0,1).flatten(1).double()
def scatter(x,conv,centered):
    if centered and conv.kernel_size==(3,3):return moment(x)
    width=conv.weight[0].numel()
    gram=x.new_zeros((width,width),dtype=torch.float64)
    total=x.new_zeros(width,dtype=torch.float64)
    n=0
    for chunk in x.split(2):
        z=columns(chunk,conv)
        n+=z.shape[1];gram.addmm_(z,z.T)
        if centered:total+=z.sum(1)
        del z
    if centered:gram.addr_(total,total,alpha=-1./n)
    return gram.cpu().numpy()

def extend(gram,previous,tau,centered):
    if centered or previous is not None:
        return update(gram,previous,tau)
    vals,U=np.linalg.eigh((gram+gram.T)*.5)
    vals=np.maximum(vals[::-1],0)
    total=vals.sum()
    assert np.isfinite(total) and total>0
    cum=np.cumsum(vals)/total
    k=min(len(cum),int(np.searchsorted(cum,tau,side='left'))+1)
    B=U[:,::-1][:,:k].copy()
    error=float(np.abs(B.T@B-np.eye(k)).max(initial=0.))
    assert error<2e-5 and cum[k-1]>=tau-1e-10
    assert k==1 or cum[k-2]<tau+1e-10
    return B,dict(rank=k,dim=B.shape[0],added=k,previous=0,covered=float(cum[k-1]),orthogonality=error)
def chosen(opt):
    return list(range(opt.features))+([19] if opt.output in ('all','old') else [])

@torch.no_grad()
def make_basis(net,key,seed,t,x,previous=None):
    """Extract on 16 train slices. The caller restores state when replaying a completed stage."""
    opt=OPTIONS[key]
    use=chosen(opt)
    assert t in (0,1,2) and (t!=1 or len(previous)==len(use))
    preset=t==0 and opt.gram=='centered' and opt.tau==.97
    result=[];details=[]
    if preset:
        common=P('weights')/f'{seed}_1_common'
        from core import read
        existing=read(common/'state.json')
        for i in range(opt.features):
            basis=np.load(common/f'b_{i}.npy',allow_pickle=False)
            result.append(basis)
            details.append(existing['basis'][i])
        if len(use)==opt.features:return result,details
    if x is None:x,_=load_task(t)
    ids=torch.from_numpy(order(seed,t,999)[:16]).cuda()
    net.train()
    endpoint=net.features(x[ids].contiguous(memory_format=torch.channels_last))
    assert len(net.act)==19
    if t<2:
        layers=modules(net)
        features=list(net.act.values())+[endpoint]
        for pos in range(len(result),len(use)):
            i=use[pos]
            centered=opt.gram=='centered'
            gram=scatter(features[i],layers[i],centered)
            basis,record=extend(gram,previous[pos] if previous is not None else None,opt.tau+.001*t,centered)
            assert np.isfinite(basis).all() and basis.shape[0]==layers[i].weight[0].numel()
            result.append(basis);details.append(record)
            del gram
        assert len(result)==len(use)
    net.act.clear()
    return result,details

def initial(net,key,seed):
    sd=frozen(key,seed,0)
    net.load_state_dict(sd,strict=True)
    b,r=make_basis(net,key,seed,0,None)
    net.load_state_dict(sd,strict=True)
    assert int(net.bn1.num_batches_tracked)==28201
    return b,r

def row_slice(mode,t):
    assert t in (1,2)
    if mode=='all':return slice(0,8)
    if mode in ('old','freeze_old'):return slice(1,4 if t==1 else 6)
    return slice(0,0)

@torch.no_grad()
def project(layers,mats,mode,t,audit=False):
    count=len(layers)-1
    assert count in (10,19)
    assert len(mats)==count+int(mode in ('all','old'))
    maximum=[];ratios=[]
    for p,mat in zip(layers[:count],mats[:count]):
        g=p.grad.flatten(1)
        new=g-g@mat
        if audit:
            scale=g.norm().clamp_min(1e-9)
            maximum.append((new@mat).norm()/scale)
            ratios.append(new.norm()/scale)
        p.grad.copy_(new.reshape_as(p))
    # A 1x1 channels-last gradient can alias its flattened view with different strides.
    head=layers[-1].grad.flatten(1).clone()
    rows=row_slice(mode,t)
    if audit:ref=head.clone()
    if mode in ('all','old'):
        mat=mats[-1];g=head[rows]
        assert mat.shape==(32,32)
        head[rows]=g-g@mat
    elif mode=='freeze_old':
        head[rows]=0.
    else:assert mode=='none'
    layers[-1].grad.copy_(head.reshape_as(layers[-1]))
    if audit:
        outside=torch.ones(8,device=head.device,dtype=torch.bool)
        outside[rows]=False
        assert torch.equal(ref[outside],head[outside])
        err=float(torch.stack(maximum).max())
        remaining=float(torch.stack(ratios).mean())
        coverage=None
        if mode in ('all','old'):
            coverage=float((head[rows]@mats[-1]).norm()/ref[rows].norm().clamp_min(1e-9))
            assert coverage<1e-4
        if mode=='freeze_old':assert not torch.count_nonzero(head[rows])
        assert err<1e-4 and remaining<=1.0001
        return dict(feature_error=err,average_remaining=remaining,row_count=rows.stop-rows.start,
                    output_error=coverage,unprotected_unchanged=True)
