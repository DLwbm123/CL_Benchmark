"""Train one candidate from the exact shared first-task endpoint. No selection here."""
import gc,math,time
from core import P,save,read,emit,torch,validate_sd
from paired_train import order,load_task,save_tensor
from projector import new_model,loss_fn,matrices,filters
from protection import project,make_basis,configure,initial
from validation_only import folder,frozen,path
from search_spec import OPTIONS

def bn(net):
    norms=[m for m in net.modules() if isinstance(m,torch.nn.BatchNorm2d)]
    scale=torch.cat([v.detach().flatten() for m in norms for v in (m.weight,m.bias)])
    runs=torch.cat([v.detach().flatten() for m in norms for v in (m.running_mean,m.running_var)])
    return scale,runs
class Loop:
    def __init__(self,net,opt,t,bases):
        self.net=net
        self.params=configure(net,opt)
        self.layers=filters(net)[:opt.features]+[net.last.weight]
        self.opt=opt
        self.t=t
        self.projectors=matrices(bases)
        self.objective=loss_fn('uce',t)
        self.lr=None
        self.probe=None
        self.warm=0
        self.graph=None
    def step(self,x,y):
        self.net.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            z=self.net(x)
        cost=self.objective(z.float().contiguous(),y)
        cost.backward()
        with torch.no_grad():
            check=self.probe is None
            r=project(self.layers,self.projectors,self.opt.output,self.t,check)
            if check:self.probe=r
            torch._foreach_add_(self.params,[p.grad for p in self.params],alpha=-self.lr)
        return cost.detach()
    def update(self,x,y,lr):
        if self.lr!=lr:
            self.clear();self.lr=lr
        if len(y)!=8 or self.warm<6:
            self.warm+=1
            return self.step(x,y)
        if self.graph is None:
            self.x=x.clone();self.y=y.clone()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.value=self.step(self.x,self.y)
        else:
            self.x.copy_(x);self.y.copy_(y)
        self.graph.replay()
        return self.value
    def clear(self):
        self.net.zero_grad(set_to_none=True)
        self.net.act.clear()
        self.graph=None
        self.x=self.y=self.value=None
        self.warm=0

def fit(net,key,seed,t,bases,ranks,serial):
    opt=OPTIONS[key]
    start=time.time()
    x,y=load_task(t)
    loop=Loop(net,opt,t,bases)
    w0=net.last.weight.detach().flatten(1).clone()
    scale0,runs0=bn(net)
    before=int(net.bn1.num_batches_tracked)
    assert before==t*28201
    losses=[]
    emit(event='begin',serial=serial,setting=key,seed=seed,stage=t+1)
    for epoch in range(150):
        lr=.008 if epoch<80 else .004
        cost=torch.zeros((),device='cuda')
        for idx in torch.from_numpy(order(seed,t,epoch)).cuda().split(8):
            cost+=loop.update(x[idx].contiguous(memory_format=torch.channels_last),y[idx],lr)
        score=float(cost)/188
        if not math.isfinite(score):raise FloatingPointError((key,seed,t,epoch))
        losses.append(score)
        if epoch in (0,4,79,80) or (epoch+1)%10==0:
            assert int(net.bn1.num_batches_tracked)==before+188*(epoch+1)
            note=dict(serial=serial,setting=key,seed=seed,stage=t+1,epoch=epoch+1,seconds=time.time()-start,lr=lr,
                      loss=score,peak_mib=int(torch.cuda.max_memory_reserved()/2**20))
            emit(**note)
            save('state/variant_progress.json',dict(time=time.time(),**note))
    probe=loop.probe
    loop.clear()
    del loop
    w1=net.last.weight.detach().flatten(1)
    drift=(w1-w0).norm(dim=1).cpu().tolist()
    old=4 if t==1 else 6
    if opt.output=='freeze_old':assert max(drift[1:old])==0.
    next_bases,next_ranks=make_basis(net,key,seed,t,x,bases)
    scale,runs=bn(net)
    norm=float((scale-scale0).norm())
    shift=float((runs-runs0).norm())
    if not opt.bn_affine:assert norm==0.
    assert all(int(m.num_batches_tracked)==(t+1)*28201 for m in net.modules() if isinstance(m,torch.nn.BatchNorm2d))
    state={k:q.detach().cpu().contiguous() for k,q in net.state_dict().items()}
    validate_sd(state)
    save_tensor(path(key,seed,t),state)
    out=dict(setting=key,seed=seed,stage=t+1,probe=probe,drift=drift,bn_affine_l2=norm,bn_buffer_l2=shift,
             bases=ranks,iterations=28200,losses=losses,seconds=time.time()-start,peak_mib=int(torch.cuda.max_memory_reserved()/2**20))
    save(folder(key,seed)/f't{t+1}.json',out)
    emit(event='stage_complete',serial=serial,setting=key,seed=seed,stage=t+1,seconds=out['seconds'])
    return next_bases,next_ranks

def run_candidate(key,seed,serial):
    assert key!='F' and key in OPTIONS
    root=folder(key,seed)
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    assert not root.is_symlink() and root.resolve().parent==P('variants').resolve()
    st=root/'done.json'
    if st.is_file():
        old=read(st)
        assert old['setting']==key and old['seed']==seed and old['config']==OPTIONS[key].public()
        assert all(path(key,seed,t).is_file() for t in (1,2))
        return old
    started=time.time()
    net,_=new_model(seed)
    net=net.to(memory_format=torch.channels_last)
    bases,ranks=initial(net,key,seed)
    for t in (1,2):
        if (root/f't{t+1}.json').is_file():
            sd=frozen(key,seed,t)
            net.load_state_dict(sd,strict=True)
            if t==1:
                bases,ranks=make_basis(net,key,seed,t,None,bases)
                net.load_state_dict(sd,strict=True)
            continue
        bases,ranks=fit(net,key,seed,t,bases,ranks,serial)
    elapsed=time.time()-started
    out=dict(setting=key,seed=seed,serial=serial,config=OPTIONS[key].public(),seconds=elapsed,complete=True)
    save(st,out)
    emit(event='candidate_complete',**out)
    del net,bases
    gc.collect();torch.cuda.empty_cache()
    return out
