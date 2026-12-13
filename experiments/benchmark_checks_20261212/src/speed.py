"""Training-only eligibility checks, no selection by validation or test score."""
from common import *
from backbone.ResUnet import resunet32
import copy
init()
x,y,_=load('domain',0,'train')
x=x[:16].cuda().contiguous(memory_format=torch.channels_last);y=y[:16].cuda().long()
metrics={}
for mode in ['tf32','bf16']:
    torch.backends.cudnn.allow_tf32=(mode=='tf32')
    from torch.backends.cuda import matmul
    for n in [8,16]:
        fix(1)
        net=resunet32('mid').cuda().to(memory_format=torch.channels_last).train()
        ps=list(net.parameters())
        def update():
            net.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=(mode=='bf16'),cache_enabled=False):
                out=net(x[:n])
            loss=F.cross_entropy(out.float(),y[:n])
            loss.backward()
            with torch.no_grad(): torch._foreach_add_(ps,[p.grad for p in ps],alpha=-.008)
            return loss.detach()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(6):update()
        torch.cuda.current_stream().wait_stream(stream)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):score=update()
        g.replay()
        torch.cuda.synchronize()
        ts=time.perf_counter()
        for i in range(80):g.replay()
        torch.cuda.synchronize()
        ms=(time.perf_counter()-ts)/80*1000
        finite(net)
        assert math.isfinite(float(score))
        metrics[mode+str(n)]=[ms,peak()]
        log(mode=mode,n=n,ms=ms,peak=peak())
        del g,net,ps
save('state/speed.json',metrics)
