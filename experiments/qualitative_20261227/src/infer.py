from pathlib import Path as P
import sys,os,time
sys.path.insert(0,str(P.cwd()/'src'))
from support import *
import random
import torch,h5py,numpy as np

def safe(p,mmap=True):
 with p.open('rb') as f:magic=f.read(4)
 return torch.load(p,weights_only=True,map_location='cpu',mmap=mmap and magic==b'PK\x03\x04')

def log(**kw):
 print(json.dumps(dict(sec=round(time.time()-start,2),**kw),allow_nan=False),flush=True)
start=time.time()
plan=rd('state/plan.json');seed=plan['seeds'];lane=os.environ['LANE']
assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID'] and torch.cuda.device_count()==1
torch.set_num_threads(1)
torch.cuda.set_per_process_memory_fraction(.14)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.benchmark=False
torch.cuda.init()
assert torch.__version__.startswith('2.7.1')
def gpucheck():
 rec=sp.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader,nounits'],text=True)
 hits=[v.split(', ') for v in rec.splitlines() if len(v.split(', '))>=3 and v.split(', ')[1]==str(os.getpid())]
 if hits: assert all(h[0]==os.environ['DEVICE_UUID'] and P(h[2]).name.startswith('python')for h in hits)
 log(pid=os.getpid(),device=os.environ['DEVICE_INDEX'],process=[h[2:]for h in hits],reserved_MiB=round(torch.cuda.max_memory_reserved()/2**20,2))
gpucheck()
os.environ['ROOT_PATH']=str(base)
code=e/'20261026/code';sys.path[:0]=[str(code),str(e/'20261213_01/src')]
from datasets.seq_prostate import SequentialProstate as D
from datasets.seq_task_incre import SequentialTaskIncre as O
from datasets.seq_mmwhs import SequentialMMWHS as C
from models.dan import DAN,addController
datasets={'D':D,'O':O,'C':C}
torch.set_num_threads(1)
def build(j,k,t,rec,i):
 if k in ['clnet','ewf']:
  name,cls={'clnet':('clnet_organ','ClnetOrgan'),'ewf':('ewf','Ewf')}[k]
  c=rec['config']
  assert rec['method']==name and rec['format']=='medical-cl-v1' and c['seed']==i and c['model']==name
  mod=import_module('models.'+name)
  settings={a.dest:a.default for a in mod.get_parser()._actions}
  settings.update(dict(c))
  settings.update(GPU_ids='0',test_only=True,base_dir=str(run),output_folder=str(run/'tmp'))
  args=Namespace(**settings)
  ds=datasets[j]
  obj=getattr(mod,cls)(ds.get_backbone(args),ds.get_loss(),args,None)
  sd=rec['model']
  if k=='clnet':
   sd={n[4:]:v for n,v in sd.items() if n.startswith('net.')}
   obj=obj.net
  return obj,sd
 args=Namespace(model=k,multihead=(k=='dan' or j=='O'),baseline_size='mid',controlType='linear',rnk_ratio=.5,lr=.008,lr_decay_rate=.5,lr_decay_epoch=80,GPU_ids='0',inputsize=256)
 net=datasets[j].get_backbone(args)
 if k=='dan':
  net=DAN(net,None,args,None).net
  for _ in range(t-1):addController(net,'linear',.5)
 if j=='C' and k=='joint':
  assert rec['seed']==i and rec['epoch']==150
  rec=rec['weights']
 return net,rec
def match(j,k,t,d,i,a):
 c=e/'20261217_01/private'
 actual=dice(a)
 mode='mean'
 if j=='C':
  if k=='joint':
   prev=rd(e/f'20261214_01/private/counts_{i}.json')['whole']
   assert np.array_equal(a,np.array(prev['cases'])[:,1:,:])
   expected=prev['fg']
  else:
   prev=rd(c/f'{k}_{i}.json')
   if k in ['sgd','mib','ewf']:
    expected=np.asarray(prev['v'+str(t)])
    mode='class'
   else:
    expected=np.asarray(prev['matched' if k=='dan' else 'sc']['fg'])
    mode='patient'
 elif j=='F':
  expected=np.asarray(rd(e/f'20261214_02/private/d{i}.json')[str(t)][d]['blocks'])[:,0]*100
  mode='patient'
 elif j=='D' and k in ('cauaug','ted'):
  z=rd(e/f'20261225_01/private/{k}_{int(k=="ted")}_{i}.test.json')['stages']['slice'][t-1][d]
  assert np.array_equal(a[:,0,:],np.asarray(z)[:,:3]),(j,k,t,'individual counts')
  expected=rd(e/f'20261225_01/results/{k}_{i}.test.json')['values']['slice']['matrix'][t-1][d]
 elif j=='D' and k=='joint':
  expected=rd(e/f'20261223_01/results/{i}_last.json')['site_means'][d]
 elif j=='D' and t==4:
  z=rd(e/f'20261218_01/local/domain_sgd_{i}_3.json')[str(d)]
  assert np.array_equal(a[:,0,:],np.asarray(z)[:,:3])
  expected=float(dice(np.asarray(z)).mean())
 elif j=='O' and t!=4:
  idx={'sgd':0,'er':2,'dan':3}[k]
  expected=100*rd(e/f'20261212_routing/r{idx}_{i}.json')['stages'][t-1]['oracle']['dice'][d]
 else:
  name='domain' if j=='D' else 'organ'
  expected=rd(c/f'{name}_{k}_{i}.json')['data'][d][0]
 target=actual if mode=='class' else actual.mean(axis=1) if mode=='patient' else actual.mean()
 assert np.shape(target)==np.shape(expected)
 gap=float(np.max(np.abs(target-expected)))
 limit=1e-5 if j=='F' else 1e-7
 assert gap<=limit,(j,k,t,d,'score mismatch',gap,float(target.mean()),float(np.mean(expected)))
 return dict(level=mode,max_error_pp=gap,score=float(actual.mean()),archive=float(np.mean(expected)))
def ready(j,k,t,d):
 p=stem(j,k,t,d)
 return p.with_suffix('.npz').is_file() and p.with_suffix('.json').is_file() and rd(p.with_suffix('.json')).get('passed')
def emit(j,k,t,d,i,pred,y,ends):
 p=stem(j,k,t,d)
 assert pred.shape==y.shape and pred.dtype==np.uint8
 labels=range(1,6 if t==2 else 8) if j=='C' else [1]
 assert pred.max()<=max(labels)
 a=counts(pred,y,ends,labels)
 assert (a[:,:,2]>0).all()
 result=match(j,k,t,d,i,a)
 tmp=p.with_suffix('.tmp')
 with tmp.open('wb') as z:np.savez_compressed(z,pred=pred)
 tmp.replace(p.with_suffix('.npz'))
 meta=dict(group=j,method=k,stage=t,dataset=d,seed=i,cases=len(ends),slices=len(pred),passed=True,**result)
 save(p.with_suffix('.json'),dict(**meta,volumes=a.tolist()))
 log(**meta)
@torch.no_grad()
def predict(net,j,k,t,d,i,x):
 a=torch.from_numpy(x)[:,None].cuda()
 if k in ['ted','cauaug']:
  import assessment as aa
  a=aa.scale(a.contiguous(memory_format=torch.channels_last))
  if k=='ted':a=a.clamp(.001,.99)
  else:
   with torch.random.fork_rng(devices=[0]):
    torch.manual_seed(750000+i*10+d)
    a=torch.cat([aa.ck(v) for v in a.split(1)])
  assert torch.isfinite(a).all()
  buf=[z.detach().clone()for z in net.buffers()]
  aa.setmode(net,'slice')
  pred=aa.predict(net,a,'slice')
  assert all(torch.equal(z,b)for z,b in zip(net.buffers(),buf))
  return pred.byte().cpu().numpy()
 joint=j=='D' and k=='joint'
 if joint:a=a.contiguous(memory_format=torch.channels_last)
 data=[]
 for v in a.split(16 if joint else 12):
  if k=='dan' and j=='C':
   z=[net.logits(net.features(v,b),b) for b in range(3)]
   z=torch.cat([z[0][:,:4],z[1][:,4:6],z[2][:,6:8]],1)
  elif k=='dan':z=net.logits(net.features(v,d),d)
  elif j=='C':z=net(v,3)[:,:6 if t==2 else 8]
  elif joint:z=net(v)
  else:z=net(v,d)
  assert torch.isfinite(z).all()
  data.append(z.argmax(1).byte())
 return torch.cat(data,dim=0).cpu().numpy()
def run_standard(j):
 i=seed[j]
 if j=='D':sys.path.insert(0,str(e/'20261225_01/src'))
 tests=sorted({d for group,k,t in specs() if group==j for d in data_indices(j,t)})
 dataset={d:read_test(j,d) for d in tests}
 log(group=j,seed=i,totals=[[len(v[2]),len(v[1])]for v in dataset.values()])
 fail=0
 for group,k,t in specs():
  if j!=group:continue
  ds=[d for d in tests if d in data_indices(j,t) and not ready(j,k,t,d)]
  if not ds:continue
  try:
   random.seed(i);np.random.seed(i);torch.manual_seed(i)
   rec=safe(file(j,k,t,i))
   net,sd=build(j,k,t,rec,i)
   net.load_state_dict(sd,strict=True)
   if k=='ewf':net.WHS=True
   net=net.cuda().eval()
   if j=='D' and k in ['ted','cauaug','joint']:net=net.to(memory_format=torch.channels_last)
   del rec,sd
   for d in ds:
    x,y,ends=dataset[d]
    pred=predict(net,j,k,t,d,i,x)
    emit(j,k,t,d,i,pred,y,ends)
    del pred
  except Exception as ex:
   import traceback
   log(failed=[j,k,t],error=type(ex).__name__)
   traceback.print_exc()
   if isinstance(ex,torch.cuda.OutOfMemoryError):raise
   fail+=1
  finally:
   net=sd=rec=None
   gc.collect()
 if fail:log(unresolved=fail)
 return fail
def run_expansion():
 j='F';k='sam';d=1;i=seed[j]
 if all(ready(j,k,t,d) for t in range(2,7)):return
 source=e/'20261201';os.chdir(source)
 try:
  os.environ.update(BUNDLE_DATA=str(base/'data'),REFERENCE_CODE=str(e/'20261026/code'))
  sys.path.insert(0,str(source))
  import extra as legacy
  core=legacy.core
 finally:os.chdir(run)
 assert core.ROOT==source
 cfg=next(c for lane in rd(source/'extension_plan.json')['D6'].values() for c in lane if not c.get('test') and c['seed']==i)
 assert cfg['rank']==8 and cfg['alpha']==16 and cfg['eval_batch']==8
 assert core.FILES['domain'][1][d]=='ISBI_1.5'
 x,y,ends=read_test(j,d)
 torch.manual_seed(i)
 torch.backends.cudnn.allow_tf32=True
 net=core.Model('D3',8,16).cuda()
 xx=torch.from_numpy(x).cuda()
 log(group=j,seed=i,totals=[[len(ends),len(y)]])
 for t in range(1,7):
  if t>1:legacy.expand(net,cfg)
  rec=safe(file(j,k,t,i))
  assert rec['stage']==t and rec['replay'] is None
  legacy.load_delta(net,rec['delta'])
  net.eval()
  if t==1 or ready(j,k,t,d):continue
  pred=[]
  with torch.no_grad():
   for a,b in zip([0]+ends[:-1],ends):
    for v in xx[a:b].split(8):
     with torch.autocast('cuda',dtype=torch.bfloat16):z=net(v)
     assert torch.isfinite(z).all()
     pred.append((z[:,0]>0).byte())
  emit(j,k,t,d,i,torch.cat(pred).cpu().numpy(),y,ends)
  del pred,rec
fail=0
for group in lane:
 if group=='F':
  gc.collect();torch.cuda.empty_cache();run_expansion()
 else:fail+=run_standard(group)
gpucheck()
log(done=True,failures=fail)
sys.exit(1 if fail else 0)
