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

def indexed(x,y,batches):
    sizes=[len(q) for q in batches]
    idx=torch.from_numpy(np.fromiter((i for q in batches for i in q),dtype=np.int64)).cuda()
    for a in idx.split(sizes):
        yield x[a].contiguous(memory_format=torch.channels_last),y[a],a

