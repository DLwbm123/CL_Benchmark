"""Test the exact online update, sample schedule, step size and graph mechanics."""
from engine import *
import copy
init()
torch.backends.cudnn.deterministic=False
torch.backends.cudnn.allow_tf32=True
x,y,_=load('domain',0,'train')
x,y=tensor_to(x,y)
net=prepare_net(1)
step=Step(net,F.cross_entropy,8,True)
metrics={}
idx=torch.arange(8,device='cuda')
for n in [8,16]:
    net=prepare_net(1)
    step=Step(net,F.cross_entropy,n,True)
    a=x[:n].contiguous(memory_format=torch.channels_last)
    b=y[:n]
    for _ in range(7):step(a,b)
    for epoch in [0,80]:
        before=copy.deepcopy(net)
        step.lr(epoch)
        loss=float(step(a,b))
        before.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):v=before(a)
        ref=F.cross_entropy(v.float(),b)
        ref.backward()
        with torch.no_grad():
            for p in before.parameters():p.sub_(p.grad*(.008 if epoch==0 else .004))
        err=max(float((v.float()-before.state_dict()[k].float()).abs().max()) for k,v in net.state_dict().items())
        log(n=n,epoch=epoch,loss=loss,reference=ref.item(),maxerr=err)
        assert abs(loss-ref.item())<.0001 and err<.001
    torch.cuda.synchronize();ts=time.perf_counter()
    for i in range(96):
        v=step(a,b)
    torch.cuda.synchronize()
    metrics[str(n)]=1000*(time.perf_counter()-ts)/96
    assert math.isfinite(v.item()) and int(net.bn1.num_batches_tracked)==105
    step.clear();log(n=n,ms=metrics[str(n)],memory=peak())
for j in [0,1]:
    seed=2
    ids=permutation(seed,j,0,83)
    assert np.all(np.sort(ids)==np.arange(83))
    r=Reservoir(seed);r.begin(x[:83],y[:83]);batches=r.epoch(ids)
    g=np.random.RandomState(seed);buf=[];num=0
    for i in range(0,83,8):
        q=ids[i:i+8].tolist()
        replay=[buf[z] for z in g.choice(len(buf),min(len(buf),8),replace=False)] if buf else []
        assert batches[i//8]==q+replay
        for z in q:
            k=num if num<32 else int(g.randint(0,num+1))
            if k>=len(buf) and k<32:buf.append(z)
            elif k<32:buf[k]=z
            num+=1
    assert buf==r.slots
    r.finish(x[:83],y[:83])
    x2,y2=r.begin(x[:10],y[:10])
    assert torch.equal(x2[-32:],x[:83][buf]) and torch.equal(y2[-32:],y[:83][buf])
net=prepare_net(2)
pr,anchor=fisher(net,x[:15],y[:15],2,1,None)
assert int(net.bn1.num_batches_tracked)==15
results=fit(net,x[:65],y[:65],2,1,objective(net,pr,anchor),epochs=2,context='check')
assert int(net.bn1.num_batches_tracked)==33 and len(results)==2
assert all(math.isfinite(v) for v in results)
save('state/qualified.json',dict(ms=metrics,precision='bf16_autocast_fp32_master',checks_passed=True))
log(done=True,peak=peak())
