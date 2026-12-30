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
        assert J.read('state/locked.json')['count']==40
    x,y,ends=load(s,j-1,split)
    assert (len(x),len(ends))==(ns[pos],npats[pos]) and y.min()==0 and y.max()==1
    return x,y,ends
@torch.no_grad()
def score(net,idx,split):
    net.eval()
    saved=[x.clone() for x in net.buffers()]
    x,y,ends=dataset(idx,split)
    pieces=[]
    k=J.job(idx)[1]-1
    for l in range(0,len(x),8):
        xb=x[l:l+8].cuda().contiguous(memory_format=torch.channels_last)
        z=net(xb,k) if hasattr(net,'_job_head') else net(xb)
        assert z.dtype==torch.float32 and z.shape[1]==2
        assert torch.isfinite(z).all()
        pieces.append(counts_binary(z.argmax(1),y[l:l+8].cuda()))
    assert all(torch.equal(x,y)for x,y in zip(net.buffers(),saved))
    raw=case_counts(torch.cat(pieces),ends)
    ds=[200.*a/(b+c)for a,b,c,_ in raw]
    assert 0<=min(ds)<=max(ds)<=100
    return sum(ds)/len(ds),raw
def counters(net,n):
    checks=[int(t.num_batches_tracked)for t in net.modules()if isinstance(t,torch.nn.BatchNorm2d)]
    assert checks and set(checks)=={n}
def train(idx):
    assert not P('state/locked.json').exists() and not J.valid(idx)
    s,j,_,_,seed=J.job(idx)
    net=build(s,j-1,seed)
    x,y,_=dataset(idx,'train')
    x,y=tensor_to(x,y)
    n=len(x)
    it=(n+7)//8
    path=J.file(idx)
    start=0
    trace=[]
    if path.exists():
        obj=torch.load(path,map_location='cpu',weights_only=True)
        assert obj['index']==idx and obj['seed']==seed and obj['weight']==8
        start=obj['epoch']
        trace=obj['trace']
        assert len(trace)==start and 0<start<=150
        net.load_state_dict(obj['model'])
        del obj
    net.train()
    counters(net,start*it)
    step=Step(net,loss,8)
    begin=time.time()
    for ep in range(start,150):
        step.lr(ep)
        order=permutation(seed,j-1,ep,n)
        assert np.array_equal(np.sort(order),np.arange(n))
        parts=[order[l:l+8]for l in range(0,n,8)]
        total=torch.zeros((),device='cuda')
        for xb,yb,_ in indexed(x,y,parts):
            total.add_(step(xb,yb)*len(yb))
        avg=float(total)/n
        assert math.isfinite(avg)
        num=ep+1
        assert int(net.bn1.num_batches_tracked)==num*it
        trace.append(avg)
        if num%25==0:
            finite(net)
            counters(net,it*num)
            save_torch(path,dict(index=idx,seed=seed,weight=8,model=net.state_dict(),trace=trace,epoch=num))
        info=dict(index=idx,scenario=s,task=j,seed=seed,epoch=num,updates=num*it,avg_loss=avg,elapsed=time.time()-begin,start_epoch=start,peak_mib=peak(),time=time.time())
        J.dump(J.result(idx),info)
        if num==1 or num%10==0:log(**info)
    step.clear()
    del x,y
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
    counters(net,150*it)
    val,raw=score(net,idx,'val')
    save('private/v%d.json'%idx,raw)
    info=J.read(J.result(idx))
    info.update(val_dice=val,peak_mib=peak(),time=time.time())
    J.dump(J.done(idx),info)
    log(finished=True,**info)
def evaluate():
    assert J.read('state/locked.json')['count']==40 and all(J.valid(i)for i in range(40))
    out=[]
    for idx in range(40):
        s,j,_,_,seed=J.job(idx)
        net=build(s,j-1,seed)
        ck=torch.load(J.file(idx),map_location='cpu',weights_only=True)
        assert ck['index']==idx and ck['seed']==seed and ck['epoch']==150 and ck['weight']==8
        net.load_state_dict(ck['model'])
        counters(net,J.steps(idx))
        val=J.read(J.done(idx))['val_dice']
        test,raw=score(net,idx,'test')
        save('private/t%d.json'%idx,raw)
        out.append(dict(scenario=s,task=j,seed=seed,val_dice=val,test_dice=test))
        del net,ck
        log(assessed=idx+1)
    assert len(out)==40
    f=P('results/reference.part')
    with f.open('w',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    f.replace('results/reference.csv')
    J.dump('state/eval.json',dict(count=len(out),time=time.time()))
if __name__=='__main__':
    init()
    check_loss()
    idx=int(os.environ['UNIT'])
    if idx<40:train(idx)
    elif idx==40:evaluate()
    else:raise ValueError('index')
