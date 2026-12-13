"""Locked re-evaluation of pre-selected pretrained stage snapshots."""
from common import *
from functools import lru_cache
from torch.utils.data import DataLoader,TensorDataset
sys.path.insert(0,str(source))
from ted_components import ted_components
from source_components import cauaug_components
refs=base/'references'/'20261109_shared_sources'
init()
torch.backends.cudnn.deterministic=False
torch.backends.cudnn.allow_tf32=True
SEEDS=(41,43,47,53,59)
@lru_cache(None)
def ds(m,j,part):
    x,y,ends=load('domain',j,part)
    if part=='val':
        trim=ends[0];x=x[trim:];y=y[trim:];ends=[i-trim for i in ends[1:]]
    lo=x.amin((2,3),keepdim=True);span=x.amax((2,3),keepdim=True)-lo
    x=torch.where(span>0,(x-lo)/span.clamp_min(1e-12),torch.zeros_like(x))
    if m=='ted':x=x.clamp(.001,.99)
    return TensorDataset(x, y.long()),ends
@torch.no_grad()
def evaluate(net,m,agent,seed,j,part):
    dataset,ends=ds(m,j,part)
    bn={k:v.detach().clone() for k,v in net.named_buffers()}
    net.train()
    z=[];finite_flag=torch.tensor(True,device='cuda')
    with torch.random.fork_rng(devices=[0]):
        if m=='cauaug':
            torch.manual_seed(100000+seed*10+j+1)
            torch.cuda.manual_seed_all(100000+seed*10+j+1)
        for x,y in DataLoader(dataset,batch_size=1,shuffle=False,num_workers=0):
            x=x.cuda()
            if agent is not None:x=agent.cross_kernel_network(x)
            logits=net(x)
            if isinstance(logits,(tuple,list)):logits=logits[0]
            finite_flag.logical_and_(logits.isfinite().all())
            z.append(counts_binary(logits.argmax(1),y.cuda()))
    for k,v in net.named_buffers():v.copy_(bn[k])
    assert finite_flag.item() and all(torch.equal(v,bn[k]) for k,v in net.named_buffers())
    return case_counts(torch.cat(z),ends)

def run(m,seed,split):
    dest=P('private')/(m+'_'+str(seed)+'_'+split+'.json')
    if dest.exists():
        ok=read(dest)
        assert ok['method']==m and ok['seed']==seed and ok['split']==split and len(ok['stages'])==6
        return ok['max_difference']
    folder=(source/(m+'_author50') if seed<47 else e/'20261110_unet5_window'/(m+'_author_add3'))
    tag=m+'_s'+str(seed)
    report=read(folder/(tag+'.json'));ref=read(folder/(tag+'_stage_matrix.json'))
    assert report['status']=='FINISHED' and report['seed']==seed and report['method']==m
    assert report['tasks']==6 and report['epochs_per_domain']==50
    if m=='ted':cls=ted_components(refs/'TED_DCMIS')[0];agent=None
    else:
        cls,agentcls=cauaug_components(refs/'CauAug_DCMIS')
        agent=agentcls()
    net=cls((1,256,256),2).cuda()
    assert sum(p.numel() for p in net.parameters())==2313906
    result=[];errors=[];epochs=[]
    for t in range(1,7):
        cp=torch.load(folder/(tag+'_stage'+str(t)+'.pt'),map_location='cpu',weights_only=True)
        assert cp['completed_site']==t and cp['selection'][str(t)]==report['selection'][str(t)]
        assert cp['protocol']['backbone']=='author' and cp['protocol']['epochs_per_domain'][m]==50
        epochs.append(report['selection'][str(t)]['epoch'])
        net.load_state_dict(cp['model'],strict=True);finite(net);stage=[]
        for j in range(t):
            row=evaluate(net,m,agent,seed,j,split)
            if split=='val':
                err=abs(micro(row)-ref[str(t)][str(j+1)]);errors.append(err)
                if err>.001:raise ValueError((m,seed,t,j,err))
            else:assert len(row)==[3,3,8,4,8,5][j]
            stage.append(row)
        result.append(stage)
        log(track=m,seed=seed,part=split,stage=t,peak=peak())
    mx=max(errors,default=0)
    save(dest,dict(method=m,seed=seed,split=split,epochs=epochs,stages=result,max_difference=mx,peak_mib=peak()))
    return mx
for split in ['val','test']:
    if split=='test':assert read('state/medical_val.json')['count']==10
    errs=[]
    for seed in SEEDS:
        for m in ['ted','cauaug']:
            errs.append(run(m,seed,split))
    save('state/medical_'+split+'.json',dict(count=len(errs),max_difference=max(errs) if split=='val' else None,seconds=time.time()-t0))
    ds.cache_clear()
log(done=True)
