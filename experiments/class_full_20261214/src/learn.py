"""One pooled eight-way segmentation run per seed. Never opens validation or test fields."""
import copy,gc,math,time,os
from core import torch,np,P,Namespace,SequentialMMWHS,seed_all,read,save,emit,validate_sd
from cohort import N,load_training
from torch.nn import functional as F

SEEDS=(1,2,3,4,5)
EPOCHS=150; BATCH=8
STEPS=(N+BATCH-1)//BATCH
assert STEPS==563 and N%BATCH==4
def architecture(seed):
    seed_all(seed)
    args=Namespace(model='joint',multihead=False,baseline_size='mid',GPU_ids='0',inputsize=256)
    net=SequentialMMWHS.get_backbone(args)
    assert sum(p.numel() for p in net.parameters())==2916000
    assert tuple(net.last.weight.shape)==(8,32,1,1) and net.last.bias is None
    return net
def model(seed):
    return architecture(seed).to('cuda',memory_format=torch.channels_last).train()
def order(seed,epoch):
    # Separate order state per epoch allows exact recovery with stateless, unregularized SGD.
    return torch.randperm(N,generator=torch.Generator().manual_seed(100000*seed+epoch))
def rate(epoch):
    return .008 if epoch<=80 else .004
def check_counter(net,steps):
    bn=[m for m in net.modules() if isinstance(m,torch.nn.BatchNorm2d)]
    assert len(bn)==13
    assert torch.stack([b.num_batches_tracked for b in bn]).eq(steps).all().item()
def objective(net,x,y):
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        logits=net(x)
    # Preserve ordinary eight-class CE while avoiding nondeterministic CUDA NLL2d reductions.
    pixels=logits.permute(0,2,3,1).reshape(-1,8).float()
    return F.cross_entropy(pixels,y.reshape(-1),reduction='none').mean()
class Updater:
    def __init__(self,net,lr):
        self.net=net
        self.params=list(net.parameters())
        self.lr=lr
        self.warm=0
        self.graph=None
    def step(self,x,y):
        self.net.zero_grad(set_to_none=True)
        loss=objective(self.net,x,y)
        loss.backward()
        with torch.no_grad():
            torch._foreach_add_(self.params,[p.grad for p in self.params],alpha=-self.lr)
        return loss.detach()
    def update(self,x,y):
        if self.warm<6 or len(y)!=BATCH:
            self.warm+=1
            return self.step(x,y)
        if self.graph is None:
            self.x=x.clone();self.y=y.clone()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.cost=self.step(self.x,self.y)
        else:
            self.x.copy_(x)
            self.y.copy_(y)
        self.graph.replay()
        return self.cost
    def close(self):
        self.net.zero_grad(set_to_none=True)
        self.graph=None
        self.x=self.y=self.cost=None

def batch(x,y,idx):
    return x[idx].contiguous(memory_format=torch.channels_last),y[idx].long()
def preflight(x,y):
    for i in SEEDS:
        for e in (1,80,81,150):
            ids=order(i,e)
            assert torch.equal(ids.sort().values,torch.arange(N))
    # Verify pixel order, reduction and derivative against the original dense loss on CPU.
    gen=torch.Generator().manual_seed(91)
    scores=torch.randn((4,8,19,17),generator=gen,requires_grad=True)
    targets=torch.randint(0,8,(4,19,17),generator=gen)
    ref=F.cross_entropy(scores,targets)
    work=F.cross_entropy(scores.permute(0,2,3,1).reshape(-1,8),targets.flatten(),reduction='none').mean()
    ce_gap=abs(ref.item()-work.item())
    grad_gap=(torch.autograd.grad(ref,scores)[0]-torch.autograd.grad(work,scores)[0]).abs().max().item()
    assert ce_gap<1e-6 and grad_gap<1e-7
    # Compare a graph-captured update, a fresh batch, a short tail and the next replay.
    a=model(1); step=Updater(a,.008)
    ids=order(1,1).cuda()
    for idx in ids[:48].split(8):
        step.update(*batch(x,y,idx))
    b=model(1);b.load_state_dict(a.state_dict(),strict=True)
    opt=torch.optim.SGD(b.parameters(),lr=.008,momentum=0.,weight_decay=0.)
    diff=[]
    for idx in (ids[48:56],ids[56:64],ids[-4:],ids[64:72]):
        xx,yy=batch(x,y,idx)
        opt.zero_grad(set_to_none=True)
        z=objective(b,xx,yy);z.backward();opt.step()
        cost=step.update(xx,yy)
        diff.append(abs(z.item()-cost.item()))
    check_counter(a,10);check_counter(b,10)
    err=torch.stack([(u-w).abs().max().float() for u,w in zip(a.state_dict().values(),b.state_dict().values())]).max().item()
    assert math.isfinite(err) and err<5e-4 and max(diff)<5e-4,(err,diff)
    step.close()
    return dict(max_state_error=err,max_loss_error=max(diff),verified_updates=10,
                train_slices=N,batches=STEPS,permutation_checks=20,short_batch=4,ce_error=ce_gap,ce_gradient_error=grad_gap,deterministic=True)

def write_checkpoint(path,net,seed,epoch,losses,elapsed):
    check_counter(net,epoch*STEPS)
    state={k:q.detach().cpu().contiguous() for k,q in net.state_dict().items()}
    validate_sd(state)
    snap=dict(weights=state,epoch=epoch,seed=seed,losses=losses,seconds=elapsed)
    temp=path.with_suffix('.pending')
    torch.save(snap,temp)
    temp.replace(path)
def train(seed,x,y):
    start=time.time()
    path=P('weights')/f'replica_{seed}.pt'
    net=model(seed)
    losses=[];spent=0.
    if path.exists():
        snap=torch.load(path,weights_only=True,map_location='cpu')
        assert snap['seed']==seed and len(snap['losses'])==snap['epoch']<=EPOCHS
        validate_sd(snap['weights'])
        net.load_state_dict(snap['weights'],strict=True)
        losses=snap['losses'];spent=snap['seconds']
        check_counter(net,len(losses)*STEPS)
        emit(event='restore',seed=seed,epochs=len(losses))
    step=None
    for epoch in range(len(losses)+1,EPOCHS+1):
        if step is None or step.lr!=rate(epoch):
            if step is not None:step.close()
            step=Updater(net,rate(epoch))
        ids=order(seed,epoch).cuda()
        acc=torch.zeros((),device='cuda')
        for idx in ids.split(BATCH):
            acc+=step.update(*batch(x,y,idx))*len(idx)
        loss=acc.item()/N
        assert math.isfinite(loss) and loss>=0,(seed,epoch,loss)
        losses.append(loss)
        secs=spent+time.time()-start
        if epoch in (1,2,5,81) or epoch%5==0:
            check_counter(net,epoch*STEPS)
            note=dict(seed=seed,epoch=epoch,lr=rate(epoch),loss=loss,seconds=secs,
                      steps=epoch*STEPS,peak_mib=int(torch.cuda.max_memory_reserved()/2**20))
            save('state/training.json',dict(time=time.time(),**note))
            emit(**note)
        if epoch%25==0:write_checkpoint(path,net,seed,epoch,losses,secs)
    if step is not None:step.close()
    assert len(losses)==EPOCHS and path.is_file()
    record=dict(complete=True,seed=seed,epochs=EPOCHS,steps=STEPS*EPOCHS,losses=losses,
                seconds=spent+time.time()-start,parameters=sum(p.numel() for p in net.parameters()),
                peak_mib=int(torch.cuda.max_memory_reserved()/2**20))
    result=P('state')/f'trained_{seed}.json'
    if not result.exists():save(result,record)
    emit(event='trained',seed=seed,epochs=len(losses),seconds=record['seconds'])
def run():
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.35)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_bf16_supported()
    emit(split='train',device=torch.cuda.get_device_name(0),torch=torch.__version__,cudnn=torch.backends.cudnn.version())
    x,y=load_training()
    emit(loaded=len(x),channels=8)
    checks=preflight(x,y)
    save('state/numerics.json',checks)
    emit(checks=checks)
    for seed in SEEDS:
        gc.collect();torch.cuda.empty_cache()
        train(seed,x,y)
    assert all(read(f'state/trained_{i}.json')['steps']==84450 for i in SEEDS)
    save('state/train_finished.json',dict(complete=True,seeds=list(SEEDS),steps=422250,time=time.time()))
    emit(complete=True,steps=422250)
if __name__=='__main__':run()
