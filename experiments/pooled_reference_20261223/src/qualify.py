"""Check update equivalence, the learning rate switch, partial batches and 3D counts on synthetic inputs."""
from pooled import *
import copy
init()
torch.manual_seed(410)
net=model(1).train()
ref=copy.deepcopy(net)
z=torch.randn((3,2,64,64),device='cuda',dtype=torch.float32,requires_grad=True)
t=torch.randint(0,2,(3,64,64),device='cuda')
ref_cpu=z.detach().cpu().requires_grad_(True)
expected=F.cross_entropy(ref_cpu,t.cpu())
value=ce(z,t)
torch.testing.assert_close(value,expected.cuda(),rtol=1.e-5,atol=1.e-6)
torch.testing.assert_close(torch.autograd.grad(value,z)[0],torch.autograd.grad(expected,ref_cpu)[0].cuda(),rtol=1.e-5,atol=1.e-7)
step=Step(net,ce,8)
plain=Step(ref,ce,8)
for k in range(13):
    epoch=79 if k<9 else 80
    step.lr(epoch);plain.lr(epoch)
    assert abs(float(step.lr_tensor)-(.008 if k<9 else .004))<1.e-8
    size=2 if k==11 else 8
    x=torch.rand((size,1,256,256),device='cuda').contiguous(memory_format=torch.channels_last)
    y=(x[:,0]>.82).long()
    loss=step(x,y).clone()
    other=plain.calculate(x,y)
    assert torch.isfinite(loss)
    torch.testing.assert_close(loss,other,rtol=1.e-5,atol=1.e-6)
    if k==8:
        sample=(x[:2],y[:2].byte(),[2])
        score(net,[sample]*6)
        assert net.training
for x,y in zip(net.state_dict().values(),ref.state_dict().values()):
    torch.testing.assert_close(x,y,atol=1.e-6,rtol=1.e-5)
counters(net,13)
for seed in C['seeds']:
    for ep in (0,79,80,149):batches(seed,ep)
t=torch.zeros((3,256,256),device='cuda',dtype=torch.long);t[:,0,0]=1
p=t.clone();p[1:]=0
cases=case_counts(counts_binary(p,t),[1,3])
assert cases==[[1,1,1,65536],[0,0,2,131072]]
assert reduce_scores([cases]*6)[0]==50.
step.clear();plain.clear()
report=dict(verified=True,steps=13,time=time.time(),torch=torch.__version__,peak_mib=peak())
save('state/checks.done',report)
log(**report)
