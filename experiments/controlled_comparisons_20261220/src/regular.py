from paired_train import load_task,order,save_tensor
from core import *
import torch.nn.functional as F
from models.utils.loss import UnbiasedCrossEntropy
import math, gc, csv, statistics, copy

def net_for(seed):
 seed_all(seed)
 args=Namespace(model='sgd',multihead=False,baseline_size='mid',GPU_ids='0',inputsize=256)
 net=SequentialMMWHS.get_backbone(args)
 assert sum(p.numel() for p in net.parameters())==2916000
 return net.to(device='cuda',memory_format=torch.channels_last).train()

def stream(seed,t):
 return np.stack([order(seed,t,ep) for ep in range(150)])

def vector(items):
 return torch.cat([p.reshape(-1) for p in items])
def kept(net):
 ps=[p for n,p in net.named_parameters() if 'last' not in n]
 assert sum(p.numel() for p in ps)==2916000-8*32
 return ps
def update(net,params,fn,lr,x,y):
 net.zero_grad(set_to_none=True)
 with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):logits=net(x)
 func,ps,anchor,omega,increment=fn
 loss=func(logits.float().contiguous(),y)
 if omega is not None:
  delta=vector(ps)-anchor
  loss=loss+(1. if increment is None else 5.)*(omega*delta.square()).sum()
 loss.backward()
 with torch.no_grad():
  gs=[p.grad for p in params]
  if increment is not None:
   torch._foreach_clamp_min_(gs,-1.)
   torch._foreach_clamp_max_(gs,1.)
   increment.add_(vector(p.grad for p in ps).square(),alpha=.008)
  torch._foreach_add_(params,gs,alpha=-lr)
 return loss.detach()
def fisher(net,ps,x,y,func,seed,t,prev):
 net.train()
 fh=torch.zeros_like(vector(ps).detach())
 def once(a,b):
  net.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):out=net(a)
  ls=func(out.float().contiguous(),b)
  ls.backward()
  with torch.no_grad():fh.add_(vector(p.grad for p in ps).square()*ls.detach().exp())
 a,b=x[:1].clone(),y[:1].clone()
 g=torch.cuda.CUDAGraph()
 for j,i in enumerate(order(seed,t,999)):
  a.copy_(x[i:i+1]);b.copy_(y[i:i+1])
  if j<6:once(a,b)
  else:
   if j==6:
    with torch.cuda.graph(g):once(a,b)
   g.replay()
 net.zero_grad(set_to_none=True)
 if prev is not None:fh.add_(prev,alpha=.1)
 return fh
class Graph:
 def __init__(self,net,fn):
  self.net=net;self.params=list(net.parameters());self.fn=fn
  self.lr=None;self.reset()
 def reset(self):
  self.net.zero_grad(set_to_none=True);self.graph=None;self.buf=None;self.val=None;self.warm=0
 def apply(self,lr,*args):
  if self.lr!=lr:self.reset();self.lr=lr
  if len(args[0])!=8 or self.warm<6:
   self.warm+=1
   return update(self.net,self.params,self.fn,lr,*args)
  if self.graph is None:
   self.buf=[v.clone() for v in args]
   self.graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(self.graph):
    self.val=update(self.net,self.params,self.fn,lr,*self.buf)
  else:
   assert len(args)==len(self.buf)
   for b,v in zip(self.buf,args):b.copy_(v)
  self.graph.replay()
  return self.val

def key(seed,m,t,j):
 return f'r{seed}_{m}_{t}_{0 if t==0 else j}'
def fit(seed,m,t,j):
 label=key(seed,m,t,j)
 stage=P('weights')/label
 stage.mkdir(exist_ok=True)
 done=stage/'done.json'
 if done.is_file():
  assert read(done)['complete'] and (stage/'net.pt').exists() and (stage/'importance.pt').exists()
  return
 start=time.time();net=net_for(seed)
 assert m in (0,1) and j in (0,1)
 borrowed=m==0 and t==0
 if borrowed:
  prior=e/'20261219_01/weights'/f'{seed}_0_0_0'
  assert read(prior/'done.json')['updates']==28200
 elif t:prior=P('weights')/key(seed,m,t-1,j)
 if borrowed or t:
  assert read(prior/'done.json')['complete']
  net.load_state_dict(torch.load(prior/'net.pt',weights_only=True,map_location='cpu'),strict=True)
 ps=kept(net)
 anchor=vector(ps).detach().clone()
 prev=torch.load(prior/'importance.pt',weights_only=True,map_location='cuda') if t else None
 inc=torch.zeros_like(anchor) if m==1 else None
 func=UnbiasedCrossEntropy(old_cl=OFFSETS[t]+1,reduction='mean') if j and t else F.cross_entropy
 x,y=load_task(t)
 emit(begin=label,borrowed=borrowed)
 if not borrowed:
  graph=Graph(net,(func,ps,anchor,prev,inc))
  perm=torch.as_tensor(stream(seed,t),device='cuda')
  for ep in range(150):
   lr=.008 if ep<80 else .004
   acc=torch.zeros((),device='cuda')
   for idx in perm[ep].split(8):
    xx=x.index_select(0,idx).contiguous(memory_format=torch.channels_last)
    acc+=graph.apply(lr,xx,y.index_select(0,idx))
   loss=float(acc)/188
   if not math.isfinite(loss):raise FloatingPointError((label,ep,loss))
   if ep in (0,1,4,79,80) or (ep+1)%10==0:
    rec=dict(stage=label,epoch=ep+1,loss=loss,lr=lr,seconds=round(time.time()-start,2),at=time.time())
    save('state/current.json',rec);emit(**rec)
  graph.reset()
 if m==0:
  omega=fisher(net,ps,x,y,func,seed,t,prev)
 else:
  omega=inc/((vector(ps).detach()-anchor).square()+1.)
  if prev is not None:omega.add_(prev)
 assert bool(torch.isfinite(omega).all()) and omega.min()>=0 and omega.max()>0
 validate_sd(net.state_dict())
 expected=(28200+1500*(m==0))*(t+1)
 assert int(net.bn1.num_batches_tracked)==expected
 save_tensor(stage/'net.pt',net.state_dict())
 save_tensor(stage/'importance.pt',omega.detach().cpu())
 save(done,dict(complete=True,borrowed=borrowed,updates=28200,seconds=time.time()-start,code=label,bn=expected))
 emit(finished=label,seconds=round(time.time()-start,1))
REFERENCE=[[71.01972687631898,59.24029494557525],[73.0272778550903,60.001963697648335],[73.95153902299913,57.602697427641424],[71.32324760583393,63.091582292373374],[75.31059308425216,62.82520565107009]]
def foreground(out):
 c=np.asarray(out['cases'],dtype=np.float64)[:,1:,:]
 assert c.shape[0]==9 and (c[:,:,2]>0).all()
 return (200.*c[:,:,0]/c[:,:,1:].sum(2)).mean(0)
def evaluate(seed):
 assert all((P('weights')/key(seed,m,t,j)/'done.json').exists() for m in (0,1) for j in (0,1) for t in range(3))
 payload=inputs()
 for m in (0,1):
  for j in (0,1):
   rows=[];acq=[];track=[]
   for t in range(3):
    label=key(seed,m,t,j)
    path=P('private')/(label+'.json')
    if not path.exists():
     sd=torch.load(P('weights')/label/'net.pt',map_location='cpu',weights_only=True)
     validate_sd(sd)
     net=restore('sgd',t,sd)
     out=dict(whole=score(net,'sgd',3,payload),local=[score(net,'sgd',k,payload) for k in range(t+1)])
     save(path,out)
     del net,sd
    obj=read(path)
    fg=foreground(obj['whole'])
    assert abs(fg.mean()-obj['whole']['fg'])<1.e-6
    loc=[float(foreground(o).mean()) for o in obj['local']]
    acq.append(loc[-1])
    track.append(dict(stage=t+1,whole=fg.tolist(),seen=float(fg[:LIMITS[t]-1].mean()),local=loc))
   assert min(acq)>0
   a=np.array(acq)
   stats=dict(FG7=float(fg.mean()),Old5=float(fg[:5].mean()),New2=float(fg[5:].mean()),
              A_Dice=float(np.mean(loc)),BWTR=float(100*(np.array(loc[:-1])/a[:-1]-1).mean()),
              RMA=float(np.mean(a[1:]/REFERENCE[seed-1])),WCD=obj['whole']['wcd'],
              **dict(zip(['MYO','LA','LV','RA','RV','AA','PA'],fg.tolist())))
   save(P('results')/f'r{seed}_{m}_{j}.json',dict(seed=seed,method=['Online EWC','SI'][m],
       current_loss=['CE','UCE'][j],stages=track,metrics=stats))
   emit(score_cell=[seed,m,j],metrics=stats)

def report(n):
 out=[]
 for m in (0,1):
  pair=[[read(P('results')/f'r{s}_{m}_{j}.json')['metrics'] for j in (0,1)] for s in range(1,n+1)]
  for k in pair[0][0]:
   a,b=zip(*[(c[k],u[k])for c,u in pair])
   for label,v in [('CE',a),('UCE',b),('UCE minus CE',[y-x for x,y in zip(a,b)])]:
    out.append(dict(method=['Online EWC','SI'][m],metric=k,loss=label,seeds=n,mean=statistics.mean(v),sd=statistics.stdev(v) if n>1 else None))
 save('results/regular_summary.json',out)
def main():
 from retention_metrics import finalize
 finalize()
 assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
 torch.set_num_threads(2)
 torch.cuda.set_per_process_memory_fraction(.39)
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 torch.backends.cudnn.deterministic=True
 torch.backends.cudnn.benchmark=False
 assert torch.cuda.is_bf16_supported()
 emit(device=torch.cuda.get_device_name(),torch=torch.__version__,pid=os.getpid())
 for seed in range(1,6):
  for m in ([0,1] if seed%2 else [1,0]):
   fit(seed,m,0,0)
   for j in ([1,0] if seed%2 else [0,1]):
    for t in [1,2]:
     gc.collect();torch.cuda.empty_cache()
     fit(seed,m,t,j)
  gc.collect();torch.cuda.empty_cache()
  evaluate(seed)
  report(seed)
  emit(seed_done=seed)
 save('state/regular.done',dict(at=time.time(),seeds=5,cells=20,stages=50,borrowed=5))
 emit(complete=True)

if __name__=='__main__':main()
