from paired_train import load_task,order,save_tensor
from core import *
import torch.nn.functional as F
from models.utils.loss import UnbiasedCrossEntropy
try:
 from models.utils.loss import UnbiasedCrossEntropyNew
except ImportError:
 # Standalone equivalent of the historical numerical check. Training uses replay_loss.
 class UnbiasedCrossEntropyNew(torch.nn.Module):
  def forward(self, z, y):
   assert z.shape[0] == 1 and int(y.min()) == 0
   active = torch.unique(y)
   if len(active) == 1:
    return F.cross_entropy(z, y)
   lo, hi = int(active[1]), int(active[-1]) + 1
   bg = torch.cat((z[:, :lo], z[:, hi:]), 1).logsumexp(1)
   score = z.gather(1, y.unsqueeze(1)).squeeze(1)
   return (z.logsumexp(1) - torch.where(y == 0, bg, score)).mean()
import math, gc, csv, statistics, copy

def net_for(seed):
 seed_all(seed)
 args=Namespace(model='sgd',multihead=False,baseline_size='mid',GPU_ids='0',inputsize=256)
 net=SequentialMMWHS.get_backbone(args)
 assert sum(p.numel() for p in net.parameters())==2916000
 return net.to(device='cuda',memory_format=torch.channels_last).train()

def replay_loss(z,labels,mask):
 # mask contains background and the channels outside the observed label range.
 den=torch.logsumexp(z,1)
 bg=torch.logsumexp(z.masked_fill(~mask,-torch.inf),1)
 pos=z.gather(1,labels.unsqueeze(1)).squeeze(1)
 return (den-torch.where(labels==0,bg,pos)).mean()

def masks(labels):
 lo=torch.where(labels>0,labels,8).amin((1,2))
 hi=labels.amax((1,2))
 assert bool((labels.amin((1,2))==0).all())
 k=torch.arange(8,device='cuda')[None,:]
 unrelated=(k<lo[:,None])|(k>hi[:,None])
 # Archived all-background branch ultimately uses ordinary background CE.
 return torch.where((hi==0)[:,None],k==0,unrelated)[:,:,None,None].contiguous()

def stream(seed,t):
 return np.stack([order(seed,t,ep) for ep in range(150)])

def events(seed,t,ids):
 # Unbiased slot assignment after every observation, uniform pre-update read.
 n=ids.size
 rng=np.random.RandomState(9000+10*seed+t)
 writes=rng.randint(0,np.arange(t*n+1,(t+1)*n+1,dtype=np.int64))
 if t==0:writes[:32]=np.arange(32)
 slots=np.arange(32,dtype=np.int64)+1500 if t else np.full(32,-1,dtype=np.int64)
 reads=rng.randint(0,32,size=150*188)
 if not t:
  for i in range(4):reads[i]=rng.randint(0,max(1,i*8))
 # at each update only the end of the preceding minibatch is visible
 starts=(1500*np.arange(150)[:,None]+8*np.arange(188)).ravel()
 result=np.empty_like(reads);data=ids.ravel()
 pos=0
 for nslot in np.flatnonzero(writes<32):
  end=int(np.searchsorted(starts,nslot,side='right'))
  result[pos:end]=slots[reads[pos:end]]
  pos=end;slots[writes[nslot]]=data[nslot]
 result[pos:]=slots[reads[pos:]]
 assert ((result<0).sum()==(1 if t==0 else 0)) and min(slots)>=0
 if not t:assert result[0]==-1
 return result.reshape(150,188),slots

def update(net,params,fn,lr,x,y,*history):
 net.zero_grad(set_to_none=True)
 with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
  if history:past=net(history[0])
  logits=net(x)
 loss=fn(logits.float().contiguous(),y)
 if history:
  penalty=replay_loss(past.float().contiguous(),history[1],history[2])
  loss=(len(x)*loss+penalty)/(len(x)+1)
 loss.backward()
 with torch.no_grad():torch._foreach_add_(params,[p.grad for p in params],alpha=-lr)
 return loss.detach()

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

def checks():
 seed_all(1)
 gaps=[]
 for classes in [[0],[0,2],[0,1,3],[0,4,5],[0,6,7]]:
  z=torch.randn(1,8,24,24,device='cuda',requires_grad=True)
  y=torch.tensor(classes,device='cuda')[torch.randint(len(classes),(1,24,24),device='cuda')]
  q=UnbiasedCrossEntropyNew()(z,y)
  v=replay_loss(z,y,masks(y))
  g=torch.autograd.grad(q,z)[0];h=torch.autograd.grad(v,z)[0]
  gaps.append([abs(float(q.detach()-v.detach())),float((g-h).abs().max())])
 assert np.max(gaps)<2e-6
 net=net_for(1)
 fn=UnbiasedCrossEntropy(old_cl=4,reduction='mean')
 x=torch.randn(8,1,256,256,device='cuda')
 y=torch.randint(4,6,(8,256,256),device='cuda');y[:,100:,:]=0
 data=(x,y,x[:1],y[:1],masks(y[:1]))
 lr=.008;g=Graph(net,fn)
 for _ in range(6):g.apply(lr,*data)
 ref=copy.deepcopy(net)
 err=[]
 for size in [8,8,4]:
  args=(x[:size],y[:size],*data[2:])
  v=update(ref,list(ref.parameters()),fn,lr,*args)
  q=g.apply(lr,*args)
  err.append(abs((v-q).item()))
 dif=max((a-b).abs().max().item() for a,b in zip(ref.state_dict().values(),net.state_dict().values()))
 assert int(net.bn1.num_batches_tracked)==18
 assert max([dif]+err)<.0005,(dif,err)
 g.reset()
 emit(sanity='pass',replay_error=np.max(gaps),step_error=dif,loss_error=max(err))

def key(seed,m,t,j):
 return f'{seed}_{m}_{t}_{0 if t==0 else j}'
def fit(seed,m,t,j):
 code=key(seed,m,t,j)
 stage=P('weights')/code
 stage.mkdir(exist_ok=True)
 done=stage/'done.json'
 if done.exists():
  info=read(done)
  assert info['updates']==28200 and info['complete'] and (stage/'net.pt').exists()
  return
 start=time.time();net=net_for(seed)
 assert j in (0,1) and m in (0,1)
 if t:
  prior=P('weights')/key(seed,m,t-1,j)
  assert read(prior/'done.json')['complete']
  net.load_state_dict(torch.load(prior/'net.pt',map_location='cpu',weights_only=True),strict=True)
 ticks=int(net.bn1.num_batches_tracked)
 assert ticks==(28200*t if not m else 56400*t-int(t!=0))
 fn=UnbiasedCrossEntropy(old_cl=OFFSETS[t]+1,reduction='mean') if j and t else F.cross_entropy
 x,y=load_task(t);ids=stream(seed,t)
 if m:
  replay,last=events(seed,t,ids)
  replay=torch.as_tensor(replay,device='cuda')
  if t:
   prev=torch.load(prior/'slots.pt',map_location='cpu',weights_only=True)
   assert prev[0].shape==(32,1,256,256) and prev[1].shape==(32,256,256)
   x=torch.cat([x,prev[0].cuda()]);y=torch.cat([y,prev[1].cuda()])
  mask=masks(y)
 perm=torch.as_tensor(ids,device='cuda')
 graph=Graph(net,fn)
 losses=[]
 emit(begin=code,prior_bn=ticks)
 for ep in range(150):
  lr=.008 if ep<80 else .004
  acc=torch.zeros((),device='cuda')
  for k,idx in enumerate(perm[ep].split(8)):
   args=[x.index_select(0,idx).contiguous(memory_format=torch.channels_last),y.index_select(0,idx)]
   if m and (t or ep or k):
    i=replay[ep,k:k+1]
    args.extend([x.index_select(0,i).contiguous(memory_format=torch.channels_last),y.index_select(0,i),mask.index_select(0,i)])
   acc+=graph.apply(lr,*args)
  loss=float(acc)/188
  if not math.isfinite(loss):raise FloatingPointError((code,ep,loss))
  losses.append(loss)
  if ep in (0,1,4,79,80) or (ep+1)%10==0:
   count=int(net.bn1.num_batches_tracked)
   assert count-ticks==(ep+1)*188*(1+m)-int(m and t==0)
   rec=dict(stage=code,epoch=ep+1,loss=loss,lr=lr,seconds=round(time.time()-start,2),bn=count,peak_mib=int(torch.cuda.max_memory_allocated()/2**20),at=time.time())
   save('state/current.json',rec);emit(**rec)
 graph.reset()
 validate_sd(net.state_dict())
 save_tensor(stage/'net.pt',net.state_dict())
 if m:
  slots=torch.as_tensor(last,device='cuda')
  save_tensor(stage/'slots.pt',(x[slots].cpu(),y[slots].cpu()))
 save(done,dict(complete=True,updates=28200,loss=losses,seconds=time.time()-start,code=code,bn=count))
 emit(finished=code,seconds=round(time.time()-start,1))

def main():
 assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
 torch.set_num_threads(2)
 torch.cuda.set_per_process_memory_fraction(.39)
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 torch.backends.cudnn.deterministic=True
 torch.backends.cudnn.benchmark=False
 assert torch.cuda.is_bf16_supported()
 emit(device=torch.cuda.get_device_name(),torch=torch.__version__,pid=os.getpid())
 checks()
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
 save('state/complete.json',dict(at=time.time(),seeds=5,cells=20,stages=50))
 emit(complete=True)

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
   save(P('results')/f'{seed}_{m}_{j}.json',dict(seed=seed,method=['Sequential','ER'][m],
       current_loss=['CE','UCE'][j],stages=track,metrics=stats))
   emit(score_cell=[seed,m,j],metrics=stats)
def report(n):
 per=[];matrix={}
 for s in range(1,n+1):
  rows=[read(P('results')/f'{s}_{m}_{j}.json') for m in (0,1) for j in (0,1)]
  for z in rows:per.append(dict(seed=s,method=z['method'],current_loss=z['current_loss'],**z['metrics']))
  for k in rows[0]['metrics']:
   a,b,c,d=[z['metrics'][k] for z in rows]
   for label,val in zip(('Sequential_CE','Sequential_UCE','ER_CE','ER_UCE','ER_gain_CE','ER_gain_UCE','UCE_gain_Sequential','UCE_gain_ER','interaction'),(a,b,c,d,c-a,d-b,b-a,d-c,d-b-c+a)):
    matrix.setdefault((label,k),[]).append(val)
 for name,records in [('seeds',per),('summary',[dict(contrast=l,metric=k,seeds=n,mean=statistics.mean(v),sd=statistics.stdev(v) if n>1 else '') for (l,k),v in matrix.items()])]:
  tmp=P('results')/(name+'.tmp')
  with tmp.open('w',newline='')as f:
   w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
  tmp.replace(P('results')/(name+'.csv'))
if __name__=='__main__':main()
