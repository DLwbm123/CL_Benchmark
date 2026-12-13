"""Shared projection and SGD mechanics for paired Class-CL runs."""
import math
from core import *
import torch.nn.functional as F
from models.gpm import Gpm
from models.utils.loss import UnbiasedCrossEntropy

def new_model(seed,device='cuda'):
    seed_all(seed)
    args=Namespace(model='gpm',multihead=False,baseline_size='mid',GPU_ids='0',inputsize=256,
                   lr=.008,lr_decay_rate=.5,lr_decay_epoch=80,example_bsz=16,threshold=.97)
    net=SequentialMMWHS.get_backbone(args).to(device)
    return net,args
def filters(net):
    p=[v for n,v in net.named_parameters() if 'last' not in n and v.ndim==4]
    assert len(p)==len(net.map)==19
    assert all(tuple(q.shape[1:])==(nc,3,3) for q,nc in zip(p,net.in_channel))
    return p
def loss_fn(branch,t):
    if branch=='uce' and t:return UnbiasedCrossEntropy(old_cl=OFFSETS[t]+1,reduction='mean')
    return F.cross_entropy
def moment(x):
    # The archived implementation allocates n*h*w columns and keeps the
    # unused columns zero. Its PCA therefore centers using n*h*w, not k.
    n,c,h,w=x.shape
    assert h==w and h>=3
    full=n*h*w
    cols=c*9
    gram=x.new_zeros(cols,cols,dtype=torch.float64)
    total=x.new_zeros(cols,dtype=torch.float64)
    for images in x.split(2):
        patches=F.unfold(images.float(),3,1,0,1).transpose(0,1).reshape(cols,-1).double()
        gram.addmm_(patches,patches.T)
        total+=patches.sum(1)
        del patches
    gram.addr_(total,total,alpha=-1./full)
    # The scale factor 1/(full-1)^2 in the legacy covariance cancels in all ratios.
    return gram.cpu().numpy()
def update(cov,basis,threshold):
    total=np.trace(cov)
    assert np.isfinite(cov).all() and np.isfinite(total) and total>0
    if basis is None:
        residual=cov
    else:
        left=cov-basis@(basis.T@cov)
        residual=left-(left@basis)@basis.T
    eig,u=np.linalg.eigh(.5*(residual+residual.T))
    eig=np.maximum(eig[::-1],0)
    u=u[:,::-1]
    if basis is None:
        k=int(np.sum(np.cumsum(eig/eig.sum())<threshold))
        B=u[:,:k].copy()
        previous=0
    else:
        k=0
        previous=basis.shape[1]
        coverage=1.-eig.sum()/total
        for value in eig:
            if coverage>=threshold or k+previous>=len(eig):break
            coverage+=value/total
            k+=1
        B=np.concatenate((basis,u[:,:k]),axis=1)
    error=float(np.abs(B.T@B-np.eye(B.shape[1])).max(initial=0))
    assert error<2e-5,('basis not orthonormal',error)
    return B,dict(rank=B.shape[1],dim=B.shape[0],added=k,previous=previous,
                  covered=float(1.-eig[k:].sum()/total),orthogonality=error)
def matrices(bases,device='cuda'):
    if bases is None:return []
    out=[]
    for basis in bases:
        m=torch.from_numpy(basis).to(device)
        out.append((m@m.T).float())
    return out

@torch.no_grad()
def step_update(parameters,convolutions,projectors,lr):
    # Gradients may be channels-last in memory. Flatten in logical (C,H,W)
    # order on every layer to match unfold and the original contiguous model.
    if projectors:
        assert len(convolutions)==len(projectors)==19
        for p,mat in zip(convolutions,projectors):
            g=p.grad.flatten(1)
            assert g.shape[1]==mat.shape[0]==mat.shape[1]
            p.grad.copy_((g-g@mat).reshape_as(p))
    torch._foreach_add_(parameters,[p.grad for p in parameters],alpha=-lr)
def step(net,parameters,layers,projectors,loss,x,y,lr,amp):
    net.zero_grad(set_to_none=True)
    with torch.autocast('cuda',enabled=amp,dtype=torch.bfloat16,cache_enabled=False):
        logits=net(x)
    z=loss(logits.float().contiguous(),y)
    z.backward()
    step_update(parameters,layers,projectors,lr)
    return z.detach()

def check_cpu():
    import copy
    torch.set_num_threads(2)
    net,args=new_model(1,'cpu')
    conv=filters(net)
    sample=torch.randn(2,1,32,32)
    observed=[]
    def remember(mod,inputs):
        observed.append(inputs[0].detach())
    hooks=[mod.register_forward_pre_hook(remember) for mod in net.modules() if isinstance(mod,torch.nn.Conv2d)]
    with torch.no_grad():net.features(sample)
    for h in hooks:h.remove()
    assert len(observed)==19 and all(torch.equal(q,z) for q,z in zip(net.act.values(),observed))
    test=torch.randn(4,2,9,9)
    mat=np.zeros((18,4*9*9))
    col=0
    for x in test.numpy():
        for i in range(7):
            for j in range(7):
                mat[:,col]=x[:,i:i+3,j:j+3].reshape(-1)
                col+=1
    cov=moment(test)
    error=float(np.max(np.abs(cov-np.cov(mat)*(mat.shape[1]-1))))
    assert error<1e-9
    first,a=update(cov,None,.97)
    second,b=update(moment(torch.randn_like(test)),first,.971)
    assert second.shape[1]>=first.shape[1] and b['covered']>.971-1e-8
    del observed
    net.act.clear()
    original=Gpm(copy.deepcopy(net),F.cross_entropy,args,None)
    parameters=list(net.parameters())
    sample_results=[]
    projs=[]
    for layer in conv:
        b=torch.randn(layer[0].numel(),3)
        b=torch.linalg.qr(b,mode='reduced')[0]
        projs.append(b@b.T)
    for t in (0,1,2):
        labels=torch.randint(0,LIMITS[t]-OFFSETS[t],(2,32,32))
        labels[labels>0]+=OFFSETS[t]
        if t==2:
            net=net.to(memory_format=torch.channels_last)
            conv=filters(net)
            parameters=list(net.parameters())
        loss=loss_fn('uce',t)
        original.current_task=t;original.loss=loss;original.feature_mat=projs
        objective=original.observe(sample,labels,None)
        got=float(step(net,parameters,conv,projs if t else [],loss,sample,labels,.008,False))
        maximum=max(float((a-b).abs().max()) for a,b in zip(net.state_dict().values(),original.net.state_dict().values()))
        sample_results.append(dict(t=t,objective=abs(objective-got),parameters=maximum))
        assert maximum<2e-5 and abs(objective-got)<2e-5
        if t:
            z=torch.randn(2,8,32,32,requires_grad=True)
            q=z.softmax(1)
            selected=q.gather(1,labels.unsqueeze(1)).squeeze(1)
            reference=-torch.where(labels==0,q[:,:OFFSETS[t]+1].sum(1),selected).log().mean()
            actual=loss(z,labels)
            assert abs((actual-reference).item())<1e-6
            assert (torch.autograd.grad(actual,z)[0]-torch.autograd.grad(reference,z)[0]).abs().max()<1e-7
    return dict(ordered_layers=19,moment_max_abs=error,optimizer=sample_results,
                parameters=sum(p.numel() for p in parameters),loss_reference=True)
if __name__=='__main__':
    result=check_cpu()
    save('state/projector_checks.json',result)
    print(result,flush=True)
