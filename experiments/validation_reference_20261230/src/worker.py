"""Train on stored training slices and score the validation cohort. Test is a separate, locked phase."""
from engine import *
import jobs as J
from types import MethodType
import csv

def logits(self,x,k):return self.last[str(k)](x)
def build(s,k,seed):
    fix(seed)
    net=resunet32('mid')
    if s=='organ':
        width=net.last.in_channels
        net.last=torch.nn.ModuleDict({str(i):torch.nn.Conv2d(width,2,1,1,bias=False) for i in range(4)})
        net.logits=MethodType(logits,net)
        net._job_head=k
    assert sum(t.numel() for t in net.parameters())=={'domain':2915808,'organ':2916000}[s]
    return net.cuda().to(memory_format=torch.channels_last)
def loss(z,y):
    # Dense two-class CE with weighted-mean normalization, including incomplete batches.
    fg=y.float()
    weights=torch.stack((1.-fg,8.*fg),1)
    return -(weights*z.log_softmax(1)).sum()/weights.sum()
def check_loss():
    z=torch.tensor([[[[.2,.4],[.1,.6]],[[.7,.2],[.3,.8]]]],requires_grad=True)
    y=torch.tensor([[[1,0],[0,0]]])
    a,b=loss(z,y),F.cross_entropy(z,y,weight=torch.tensor([1.,8.]))
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(torch.autograd.grad(a,z)[0],torch.autograd.grad(b,z)[0])
def dataset(idx,split):
    s,j,npats,ns,seed=J.job(idx)
    pos=('train','val','test').index(split)
    if pos==2:
        assert J.read('state/locked.json')['count']==J.COUNT
    x,y,ends=load(s,j-1,split)
    assert (len(x),len(ends))==(ns[pos],npats[pos]) and y.min()==0 and y.max()==1
    return x,y,ends

def normalize(x):
    lo=x.amin((2,3),keepdim=True)
    hi=x.amax((2,3),keepdim=True)
    return ((x-lo)/(hi-lo).clamp_min(1e-6)).clamp(0,1)
def trans(seed,k,epoch,n):
    rng=np.random.RandomState(seed*100000+1000*(k+1)+epoch+47000000)
    rad=rng.uniform(-12,12,n)*np.pi/180.
    z=rng.uniform(.85,1.15,n)
    flip=rng.choice((-1,1),n)
    a,b=np.cos(rad)*z,np.sin(rad)*z
    params=np.column_stack((a*flip,-b,rng.uniform(-.06,.06,n),b*flip,a,rng.uniform(-.06,.06,n),
                         rng.uniform(.75,1.35,n),rng.uniform(-.05,.05,n)))
    return torch.as_tensor(params,dtype=torch.float32,device='cuda')
@torch.no_grad()
def augment(x,y,v):
    grid=F.affine_grid(v[:,:6].reshape(-1,2,3),x.shape,align_corners=False)
    x=F.grid_sample(x,grid,mode='bilinear',padding_mode='border',align_corners=False)
    y=F.grid_sample(y[:,None].float(),grid,mode='nearest',padding_mode='zeros',align_corners=False)[:,0].long()
    return (x.clamp(0,1).pow(v[:,6,None,None,None])+v[:,7,None,None,None]).clamp(0,1),y
def overlap_loss(z,y):
    p=z.softmax(1)[:,1]
    t=y.float()
    ce=-(torch.stack((1.-t,t),dim=1)*z.log_softmax(1)).sum(1).mean()
    return ce+1-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1)
class Adaptive(Step):
    def __init__(self,net):
        super().__init__(net,overlap_loss,8)
        self.opt=torch.optim.AdamW(self.params,lr=self.lr_tensor,weight_decay=.0001,capturable=True,fused=True)
    def lr(self,epoch):self.lr_tensor.fill_(1e-5+(J.MAX_RATE-1e-5)*.5*(1+math.cos(math.pi*epoch/149)))
    def calculate(self,x,y):
        self.net.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            out=self.net(x) if not hasattr(self.net,'_job_head') else self.net(x,self.net._job_head)
        value=self.obj(out.float(),y)
        value.backward()
        self.opt.step()
        return value.detach()
def cohort(idx,split):
    x,y,ends=dataset(idx,split)
    x=x.cuda().contiguous(memory_format=torch.channels_last)
    if idx>=40:x=normalize(x)
    return x,y.cuda(),ends
@torch.no_grad()
def score(net,idx,ds):
    training=net.training
    net.eval()
    x,y,ends=ds
    pieces=[]
    k=J.job(idx)[1]-1
    ok=torch.ones((),dtype=torch.bool,device=x.device)
    for l in range(0,len(x),8):
        xb=x[l:l+8]
        z=net(xb,k) if hasattr(net,'_job_head') else net(xb)
        assert z.dtype==torch.float32 and z.shape[1]==2
        ok.logical_and_(torch.isfinite(z).all())
        pieces.append(counts_binary(z.argmax(1),y[l:l+8]))
    raw=case_counts(torch.cat(pieces),ends)
    assert bool(ok)
    ds=[200.*a/(b+c)for a,b,c,_ in raw]
    assert 0<=min(ds)<=max(ds)<=100
    net.train(training)
    return sum(ds)/len(ds),raw
def counters(net,n):
    checks=[int(t.num_batches_tracked)for t in net.modules()if isinstance(t,torch.nn.BatchNorm2d)]
    assert checks and set(checks)=={n}
def train(idx):
    assert not P('state/locked.json').exists() and not J.valid(idx)
    s,j,_,_,seed=J.job(idx)
    cfg=J.recipe(idx)
    net=build(s,j-1,seed)
    x,y,_=dataset(idx,'train')
    x,y=tensor_to(x,y)
    if cfg!='A':x=normalize(x)
    valset=cohort(idx,'val')
    n=len(x)
    it=(n+7)//8
    path=J.file(idx)
    start=0
    trace=[]
    best=-1.;picked=0;bestmodel=None
    step=Step(net,loss,8) if cfg=='A' else Adaptive(net)
    if path.exists():
        obj=torch.load(path,map_location='cpu',weights_only=True)
        assert obj['index']==idx and obj['seed']==seed and obj['recipe']==cfg
        start=obj['epoch']; trace=obj['trace']
        best=obj['best'];picked=obj['pick'];bestmodel=obj['best_state']
        assert len(trace)==start and 0<start<=150
        net.load_state_dict(obj['model'])
        if cfg!='A' and start<150:
            step.opt.load_state_dict(obj['optim'])
            step.opt.param_groups[0]['lr']=step.lr_tensor
        del obj
    net.train()
    counters(net,start*it)
    begin=time.time()
    for ep in range(start,150):
        step.lr(ep)
        order=permutation(seed,j-1,ep,n)
        assert np.array_equal(np.sort(order),np.arange(n))
        parts=[order[l:l+8]for l in range(0,n,8)]
        if cfg!='A':params=trans(seed,j-1,ep,n)
        total=torch.zeros((),device='cuda')
        for xb,yb,ix in indexed(x,y,parts):
            if cfg!='A':xb,yb=augment(xb,yb,params[ix])
            total.add_(step(xb,yb)*len(yb))
        avg=float(total)/n
        assert math.isfinite(avg)
        num=ep+1
        val,_=score(net,idx,valset)
        assert net.training and int(net.bn1.num_batches_tracked)==num*it
        if val>best:
            best=val;picked=num
            bestmodel={k:t.detach().cpu().clone()for k,t in net.state_dict().items()}
        trace.append([num,avg,val])
        if num%25==0:
            finite(net)
            counters(net,it*num)
            if cfg!='A':assert all(int(st['step'])==num*it for st in step.opt.state.values())
            save_torch(path,dict(index=idx,seed=seed,recipe=cfg,model=net.state_dict(),trace=trace,epoch=num,best=best,pick=picked,best_state=bestmodel,
                   optim=step.opt.state_dict() if cfg!='A'and num<150 else None))
        info=dict(index=idx,scenario=s,task=j,seed=seed,recipe=cfg,epoch=num,updates=num*it,avg_loss=avg,val=val,best_val=best,best_epoch=picked,elapsed=time.time()-begin,start_epoch=start,peak_mib=peak(),time=time.time())
        J.dump(J.result(idx),info)
        if num==1 or num%10==0:log(**info)
    step.clear()
    del x,y
    c=torch.load(path,map_location='cpu',weights_only=True)
    assert len(c['trace'])==150 and max(c['trace'],key=lambda a:a[2])[0]==picked
    net.load_state_dict(c['model'])
    counters(net,150*it)
    lastval,raw=score(net,idx,valset)
    assert lastval==trace[-1][2]
    net.load_state_dict(c['best_state'])
    counters(net,picked*it)
    bestval,rawbest=score(net,idx,valset)
    assert bestval==best
    save('private/v%d.json'%idx,dict(last=raw,best=rawbest))
    info=J.read(J.result(idx))
    info.update(last_val=lastval,peak_mib=peak(),time=time.time())
    J.dump(J.done(idx),info)
    log(finished=True,**info)
def evaluate():
    lock=J.read('state/locked.json')
    assert lock['count']==J.COUNT and len(lock['picks'])==(2 if J.FOLLOWUP else 8) and all(J.valid(i)for i in J.INDICES)
    out=[];hist=[]
    for idx in J.INDICES:
        s,j,_,_,seed=J.job(idx)
        net=build(s,j-1,seed)
        ck=torch.load(J.file(idx),map_location='cpu',weights_only=True)
        done=J.read(J.done(idx))
        assert ck['index']==idx and ck['seed']==seed and ck['epoch']==150 and ck['pick']==done['best_epoch']
        testset=cohort(idx,'test')
        net.load_state_dict(ck['best_state'])
        counters(net,ck['pick']*(J.steps(idx)//150))
        b,raw=score(net,idx,testset)
        net.load_state_dict(ck['model'])
        counters(net,J.steps(idx))
        l,rawlast=score(net,idx,testset)
        save('private/t%d.json'%idx,dict(last=rawlast,best=raw))
        keys=['scenario','task','seed','recipe','best_epoch','best_val','last_val']
        out.append(dict({key:done[key]for key in keys},best_test=b,last_test=l))
        hist.extend(dict(index=idx,epoch=ep,train_loss=loss1,val_dice=v)for ep,loss1,v in ck['trace'])
        del net,ck,testset
        log(assessed=idx+1)
    assert len(out)==J.COUNT and len(hist)==150*J.COUNT
    for stem,rr in [('endpoints',out),('history',hist)]:
        if J.FOLLOWUP:stem='stability_'+stem
        f=P('results/'+stem+'.part')
        with f.open('w',newline='') as h:
            writer=csv.DictWriter(h,fieldnames=list(rr[0]))
            writer.writeheader();writer.writerows(rr)
        f.replace(f.with_suffix('.csv'))
    J.dump('state/eval.json',dict(count=len(out),time=time.time()))
if __name__=='__main__':
    init()
    check_loss()
    idx=int(os.environ['UNIT'])
    if idx in J.INDICES:train(idx)
    elif idx==80:evaluate()
    else:raise ValueError('index')
