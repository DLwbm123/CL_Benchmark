"""Shared six-site evaluation. Keep case counts private. Preserve a single RNG stream per site."""
from worker import *
prev=e/'20261220_02'
def sample(key,k,split,medical=True):
    if split=='test':
        assert P('state/locked.json').exists() and read('state/locked.json')['finalized']
    else:assert split in ('train','val')
    x,y,ends=load('domain',k,split)
    x,y=tensor_to(x,y)
    if key=='cauaug' or medical:x=scale(x)
    if key=='ted' and medical:x=x.clamp(.001,.99)
    return x,y,ends

def evaluation_data(key,split,medical=True,seed=17,mode='all'):
    assert split in ('test','val') and (mode=='all' or split=='val')
    if split=='val':assert seed==17
    out=[]
    with torch.random.fork_rng(devices=[0]),torch.no_grad():
        for k in domains:
            x,y,end=sample(key,k,split,medical)
            if key=='cauaug':
                torch.manual_seed(750000+seed*10+k)
                x=torch.cat([ck(xi) for xi in x.split(1)])
                assert torch.isfinite(x).all()
            if mode=='hold':
                start=end[0]
                x,y,end=x[start:],y[start:],[i-start for i in end[1:]]
            elif mode=='pick':
                x,y,end=x[:end[0]],y[:end[0]],end[:1]
            else:assert mode=='all'
            out.append((x,y,end))
    if split=='val':assert sum(len(z[2]) for z in out)==dict(all=17,hold=11,pick=6)[mode]
    else:assert sum(len(z[2]) for z in out)==31
    return out

def setmode(net,mode):
    net.eval()
    assert mode in ('frozen','slice')
    for layer in net.modules():
        if isinstance(layer,nn.BatchNorm2d):
            layer.train(mode=='slice')
            layer.track_running_stats=(mode!='slice')

@torch.no_grad()
def predict(net,x,mode):
    # One physical slice per batch for the source BN convention.
    if mode=='slice':
        logits=torch.cat([net(v) for v in x.split(1)])
    else:
        logits=torch.cat([net(v) for v in x.split(16)])
    assert torch.isfinite(logits).all()
    return logits.argmax(1)

@torch.no_grad()
def measure(net,data,mode,infer=None):
    buffers=[v.detach().clone() for v in net.buffers()]
    istraining=net.training
    setmode(net,mode)
    result=[]
    for x,y,ends in data:
        pred=infer(x) if infer else predict(net,x,mode)
        result.append(case_counts(counts_binary(pred,y),ends))
    setmode(net,'frozen')
    net.train(istraining)
    assert all(torch.equal(b,q) for b,q in zip(net.buffers(),buffers))
    return result

class Slice:
    """Replay one inference-mode forward with the same parameters. No mutation of running statistics."""
    @torch.no_grad()
    def __init__(self,net,x):
        state=net.training
        setmode(net,'slice')
        self.buf=x[:1].contiguous(memory_format=torch.channels_last).clone()
        self.graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):net(self.buf)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph):self.out=net(self.buf)
        a=self(x[:3])
        b=predict(net,x[:3],'slice')
        assert torch.equal(a,b)
        setmode(net,'frozen');net.train(state)
    @torch.no_grad()
    def __call__(self,x):
        logits=torch.empty((len(x),2,*x.shape[2:]),device=x.device,dtype=torch.float32,memory_format=torch.channels_last)
        for i,v in enumerate(x.split(1)):
            self.buf.copy_(v);self.graph.replay();logits[i].copy_(self.out[0])
        assert torch.isfinite(logits).all()
        return logits.argmax(1)

def means(cases):
    return [float(np.mean([200*a/(b+c) for a,b,c,_ in site])) for site in cases]
def calculate(cases):
    z=np.array([means(v) for v in cases])
    assert z.shape==(6,6) and np.all(np.isfinite(z))
    return dict(acquisition=float(z.diagonal().mean()),final=float(z[-1].mean()),old5=float(z[4,:5].mean()),old6=float(z[5,:5].mean()),BWTR=retention(z[-1],z.diagonal()),matrix=z.tolist())
def save_complete(name,**extra):
    save('state/'+name+'.done',dict(time=time.time(),**extra))
