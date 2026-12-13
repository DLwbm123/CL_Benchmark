"""Numerical correction on the two affected archived streams. No change to alpha or T."""
from engine import *
from argparse import Namespace
from datasets.seq_task_incre import SequentialTaskIncre
from datasets.seq_mmwhs import SequentialMMWHS
init()
torch.backends.cudnn.deterministic=False
torch.backends.cudnn.allow_tf32=True

def create(s,seed):
    fix(seed)
    cls=SequentialMMWHS if s=='class' else SequentialTaskIncre
    args=Namespace(model='lwf',multihead=s=='organ',baseline_size='mid')
    return cls.get_backbone(args).cuda().to(memory_format=torch.channels_last)
def warm(net,x,y,s,k,seed,epochs):
    net.eval()
    n=len(x)
    head=net.last if s=='class' else net.last[str(k)]
    # Freeze the same feature extractor in evaluation mode during the original head-only warmup.
    # Cache its deterministic training-set features in VRAM and never serialize them.
    with torch.no_grad():
        feats=torch.empty((len(x),32,256,256),device='cuda',dtype=torch.bfloat16,memory_format=torch.channels_last)
        with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
            for i in range(0,len(x),8):
                feats[i:i+8].copy_(net.features(x[i:i+8]))
            assert torch.isfinite(feats[:8]).all()
    for epoch in range(epochs):
        arr=permutation(seed,k,epoch,n,kind=1)
        score=torch.zeros((),device='cuda')
        for idx in torch.from_numpy(arr).cuda().split(8):
            head.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                logits=head(feats[idx])
            loss=F.cross_entropy(logits.float(),y[idx])
            loss.backward()
            with torch.no_grad():
                for p in head.parameters(): p.add_(p.grad,alpha=-.008)
            score+=loss.detach()
        if not torch.isfinite(score):raise FloatingPointError('warmup failure')
        if epoch in (0,24,49):log(event='warmup',epoch=epoch+1,loss=score.item()/math.ceil(len(x)/8),peak=peak())
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        target=torch.empty((n,head.out_channels,256,256),device='cuda',dtype=torch.float32,memory_format=torch.channels_last)
        for i in range(0,n,8):target[i:i+8].copy_(head(feats[i:i+8]))
        # Compare with an independent forward under the exact same channel layout.
        again=net(x[:8],k).float()
        assert (target[:8]-again).abs().max()<=.0625
    del feats
    assert torch.isfinite(target).all()
    return target
def kd(net):
    def loss(z,y,teacher):
        term=-(F.softmax(teacher.float()/2,dim=1)*F.log_softmax(z.float()/2,dim=1)).sum(1).mean()
        return F.cross_entropy(z,y)+3.0*term+.0005*vector(net.parameters()).square().sum()
    return loss
def execute(s,seed,probe=False):
    path=old/('seq-mmwhs' if s=='class' else 'seq-taskincre')/'lwf'/f'{seed:03d}'
    label=('dry_' if probe else 'stable_')+s+'_'+str(seed)
    mark=P('state')/(label+'.json')
    if mark.exists():return
    net=create(s,seed)
    net.load_state_dict(torch.load(path/'T0_latest.pth',map_location='cpu',weights_only=True),strict=True)
    finite(net)
    results=[]
    for k in range(1,3 if s=='class' else 4):
        key=f'{label}_t{k+1}'
        dest=P('weights')/(key+'.pt')
        stat=P('state')/(key+'.json')
        if dest.exists() and stat.exists():
            net.load_state_dict(torch.load(dest,map_location='cpu',weights_only=True),strict=True)
            finite(net);results.append(read(stat));continue
        start=time.time()
        x,y,ends=load(s,k,'train')
        if probe:x=x[:65];y=y[:65]
        x,y=tensor_to(x,y)
        bn=int(net.bn1.num_batches_tracked)
        net._job_head=k
        teacher=warm(net,x,y,s,k,seed,1 if probe else 50)
        assert int(net.bn1.num_batches_tracked)==bn
        stats=fit(net,x,y,seed,k,kd(net),teacher=teacher,context=key,trace='state/repair_progress.json',epochs=2 if probe else 150)
        assert int(net.bn1.num_batches_tracked)-bn==len(stats)*math.ceil(len(x)/8)
        finite(net)
        if not probe:save_torch(dest,net.state_dict())
        row=dict(task=k+1,seed=seed,scenario=s,slices=len(y),epochs=len(stats),warmup=1 if probe else 50,
                 updates=len(stats)*math.ceil(len(y)/8),loss=stats,duration=time.time()-start,peak=peak())
        save(stat,row);results.append(row)
        log(finished=key,duration=row['duration'],peak=peak())
        del teacher,x,y
        gc.collect()
        if probe:break
    save(mark,dict(completed=True,scenario=s,seed=seed,probe=probe,stages=results))
evidence=read('summary/finite.json')
for s in ['seq-mmwhs','seq-taskincre']:
    group=[q for q in evidence['rows'] if q['setting']==s and q['method']=='lwf']
    assert len(group)==5 and all(q['records'][0]['finite'] for q in group)
    assert all(q['flags']['alpha']=='3.0' and float(q['flags']['softmax_temp'])==2 and float(q['flags']['wd_reg'])==.0005 for q in group)
    assert any(any(z['available'] and not z['finite'] for z in q['records']) for q in group)
for s in ['class','organ']:execute(s,1,True)
if os.environ['STEP'].endswith(':full'):
    for seed in range(1,6):
        for s in ['class','organ']:
            execute(s,seed)
            torch.cuda.empty_cache()
log(done=True)
