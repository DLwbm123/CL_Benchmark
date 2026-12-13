"""Train-only utilities. CUDA graph replay covers a pure, fixed-shape optimizer step."""
from common import *
from backbone.ResUnet import resunet32
import gc
from contextlib import nullcontext
def save_torch(file,value):
    p=P(file);tmp=p.with_suffix('.part')
    torch.save(value,tmp);tmp.replace(p)
def prepare_net(seed):
    fix(seed)
    return resunet32('mid').cuda().to(memory_format=torch.channels_last)
def tensor_to(x,y):
    return x.cuda().contiguous(memory_format=torch.channels_last),y.cuda().long()

class Step:
    """No optimizer state except the SGD step size. The first real batches warm the graph."""
    def __init__(self,net,obj,batch,amp=True):
        self.net=net;self.obj=obj;self.size=batch;self.amp=amp
        self.params=[p for p in net.parameters() if p.requires_grad]
        self.graph=None;self.warm=0
        self.lr_tensor=torch.tensor(.008,device='cuda',dtype=torch.float32)
    def calculate(self,x,y,*extras):
        self.net.zero_grad(set_to_none=True)
        with torch.autocast('cuda',enabled=self.amp,dtype=torch.bfloat16,cache_enabled=False):
            out=self.net(x) if not hasattr(self.net,'_job_head') else self.net(x,self.net._job_head)
        value=self.obj(out.float(),y,*extras)
        value.backward()
        with torch.no_grad():
            ps=[p for p in self.params if p.grad is not None]
            gs=[p.grad for p in ps]
            torch._foreach_mul_(gs,self.lr_tensor)
            torch._foreach_sub_(ps,gs)
        return value.detach()
    def __call__(self,x,y,*extras):
        ins=(x,y)+extras
        if len(y)!=self.size or self.warm<6:
            self.warm+=1
            return self.calculate(*ins)
        if self.graph is None:
            self.buffers=tuple(q.detach().clone() for q in ins)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.value=self.calculate(*self.buffers)
        else:
            for a,b in zip(self.buffers,ins):a.copy_(b)
        self.graph.replay()
        return self.value
    def lr(self,epoch):self.lr_tensor.fill_(.008 if epoch<80 else .004)
    def clear(self):
        self.graph=None
        self.net.zero_grad(set_to_none=True)
        self.buffers=()
        gc.collect()

def permutation(seed,domain,epoch,n,kind=0):
    return np.random.RandomState(10000000*kind+seed*100000+1000*(domain+1)+epoch).permutation(n)

class Reservoir:
    """Generate the same sampling law as the project's index-by-index reservoir.
    A current-domain index is resolved only at draw time. Between domains keep 32 examples.
    """
    def __init__(self,seed):
        self.n=0;self.x=None;self.y=None;self.slots=[];self.rng=np.random.RandomState(seed)
    def begin(self,x,y):
        self.slots=list(range(-len(self.slots),0))
        self.current=len(x)
        if self.x is None:return x,y
        return torch.cat([x,self.x]),torch.cat([y,self.y])
    def epoch(self,perm):
        batches=[]
        for a in range(0,len(perm),8):
            rows=perm[a:a+8].tolist()
            drawn=[]
            if self.n:
                keys=self.rng.choice(len(self.slots),min(8,len(self.slots)),replace=False)
                drawn=[self.slots[i] for i in keys]
            batches.append(rows+drawn)
            for row in rows:
                if self.n<32:self.slots.append(row)
                else:
                    i=int(self.rng.randint(0,self.n+1))
                    if i<32:self.slots[i]=row
                self.n+=1
        return batches
    def finish(self,x,y):
        assert len(self.slots)==32
        self.x=x[self.slots].clone();self.y=y[self.slots].clone()
        return dict(seen=self.n,x=self.x.cpu(),y=self.y.cpu())
def indexed(x,y,batches):
    sizes=[len(q) for q in batches]
    idx=torch.from_numpy(np.fromiter((i for q in batches for i in q),dtype=np.int64)).cuda()
    for a in idx.split(sizes):
        yield x[a].contiguous(memory_format=torch.channels_last),y[a],a

def fit(net,x,y,seed,k,obj,mem=None,teacher=None,context=None,trace=None,epochs=150,amp=True):
    net.train()
    if mem is not None:x,y=mem.begin(x,y)
    n=len(x) if mem is None else mem.current
    step=Step(net,obj,16 if mem is not None else 8,amp=amp)
    stats=[]
    for epoch in range(epochs):
        step.lr(epoch)
        ids=permutation(seed,k,epoch,n)
        batches=mem.epoch(ids) if mem is not None else [ids[i:i+8] for i in range(0,n,8)]
        total=torch.zeros((),device='cuda')
        for xb,yb,indices in indexed(x,y,batches):
            if teacher is None:loss=step(xb,yb)
            else:loss=step(xb,yb,teacher[indices])
            total+=loss
        score=float(total)/len(batches)
        if not math.isfinite(score):raise FloatingPointError((context,k,epoch))
        stats.append(score)
        if epoch in [0,4,9,24,49,74,79,99,124,149]:
            info=dict(job=context,epoch=epoch+1,loss=score,n=n,steps=(epoch+1)*len(batches),memory=peak())
            log(**info)
            if trace:save(trace,dict(info,time=time.time()))
    step.clear()
    finite(net)
    if mem is not None:mem.finish(x,y)
    return stats

def vector(vs):
    return torch.cat([v.reshape(-1) for v in vs])
def fisher(net,x,y,seed,k,prior):
    # As in the archive, keep train mode and all BN updates, including after the last task.
    # Sum exactly one exp(CE)*grad(CE)^2 term per individual slice; do not normalize.
    net.train()
    param=list(net.parameters())
    fish=torch.zeros_like(vector(param).detach())
    def accumulate(xi,yi):
        net.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            pred=net(xi)
        loss=F.cross_entropy(pred.float(),yi)
        loss.backward()
        v=vector([p.grad for p in param])
        with torch.no_grad():fish.add_(loss.detach().exp()*v.square())
    ids=permutation(seed,k,999,len(x))
    xi=x[:1].clone();yi=y[:1].clone()
    g=torch.cuda.CUDAGraph()
    for j,i in enumerate(ids):
        xi.copy_(x[i:i+1]);yi.copy_(y[i:i+1])
        if j<6:accumulate(xi,yi)
        else:
            if j==6:
                with torch.cuda.graph(g):accumulate(xi,yi)
            g.replay()
    net.zero_grad(set_to_none=True)
    if prior is not None:fish+=prior
    assert torch.isfinite(fish).all() and fish.min()>=0 and fish.max()>0
    return fish,vector(param).detach().clone()

def objective(net,prior=None,anchor=None):
    if prior is None:return F.cross_entropy
    def loss(out,y):
        diff=vector(net.parameters())-anchor
        return F.cross_entropy(out,y)+.05*(prior*diff.square()).sum()
    return loss
