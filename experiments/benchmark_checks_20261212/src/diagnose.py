"""Targeted replay of archived evaluation anomalies, without model selection."""
from common import *
from argparse import Namespace
from datasets.seq_task_incre import SequentialTaskIncre
from datasets.seq_mmwhs import SequentialMMWHS
from models.dan import DAN,addController
init()
def restored(s,m,i,stage,tag='regular'):
    args=Namespace(model=m,GPU_ids='0',baseline_size='mid',multihead=m=='dan' or s=='organ',
                   controlType='linear',rnk_ratio=.5,lr=.008,lr_decay_rate=.5,lr_decay_epoch=80)
    cls=SequentialMMWHS if s=='class' else SequentialTaskIncre
    net=cls.get_backbone(args)
    model=None
    if m=='dan':
        model=DAN(net,None,args,None)
        net=model.net
        for _ in range(stage):addController(net,'linear',.5)
        model.current_task=3;model.WHS=(s=='class')
    folder=old/('seq-mmwhs' if s=='class' else 'seq-taskincre')/m/(('ml-' if tag=='ml' else '')+f'{i:03d}')
    path=(P('weights')/f'stable_{s}_{i}_t{stage+1}.pt' if stage>0 and tag=='stable' else folder/f'T{stage}_latest.pth')
    state=torch.load(path,map_location='cpu',weights_only=True)
    net.load_state_dict(state,strict=True)
    net.cuda().eval();finite(net)
    if model is not None:model.cuda().eval()
    del state
    return net,model

def totals(pred,y):
    t=[]
    for k in range(8):
        p=pred==k;target=y==k
        t.append(torch.stack([x.sum((1,2),dtype=torch.int64) for x in [p&target,p,target]],1))
    return torch.stack(t,1)
def result(rows,ends):
    x=torch.cat(rows).cpu().numpy()
    assert x.shape==(1350,8,3)
    assert np.all(x[:,:,1:].sum(1)==256**2) and np.all(x[:,:,0]<=x[:,:,1:].min(2))
    whs=float(np.mean((2*x[:,:,0]+1.e-5)/(x[:,:,1:].sum(2)+1.e-5)))
    cases=np.stack([x[l:r,1:,:].sum(0) for l,r in zip([0]+ends,ends)])
    assert cases.shape==(9,7,3) and np.min(cases[:,:,2])>0
    return dict(legacy=whs,cases=cases.tolist(),foreground=float((2*cases[:,:,0]/cases[:,:,1:].sum(2)).mean()))
@torch.inference_mode()
def score_class(m,i,tag,bundle):
    x,y,ends=bundle
    net,model=restored('class',m,i,2,tag)
    original=[];paired=[];changed=0
    for j in range(0,len(x),12):
        v=x[j:j+12];gt=y[j:j+12]
        if m=='dan':
            z=model(v,3)
            parts=[net.logits(net.features(v,k),k) for k in range(3)]
            corrected=torch.cat([parts[0][:,:4],parts[1][:,4:6],parts[2][:,6:8]],1)
            assert corrected.shape==z.shape and torch.isfinite(corrected).all()
            paired.append(totals(corrected.argmax(1),gt))
            changed+=int((z.argmax(1)!=corrected.argmax(1)).sum())
        else:z=net(v)
        assert torch.isfinite(z).all() and z.shape[1]==8
        original.append(totals(z.argmax(1),gt))
    r=dict(seed=i,method=m,tag=tag,original=result(original,ends))
    if m=='dan':r.update(matched=result(paired,ends),changed=int(changed),total=y.numel())
    return r
@torch.inference_mode()
def score_org(i,bundles):
    out=[]
    for j in range(4):
        net,_=restored('organ','lwf',i,j,'stable')
        stage=[]
        for k in range(j+1):
            x,y,ends=bundles[k]
            rows=[]
            for a in range(0,len(x),16):
                z=net(x[a:a+16],k)
                assert torch.isfinite(z).all()
                rows.append(counts_binary(z.argmax(1),y[a:a+16]))
            stage.append(case_counts(torch.cat(rows),ends))
        out.append(stage)
    return dict(seed=i,method='lwf',tag='stable',stages=out)

def to_device(s,k):
    x,y,ends=load(s,k,'test')
    return x.cuda(),y.cuda(),ends
def current():
    bundle=to_device('class',3)
    bg=result([totals(torch.zeros_like(y),y) for y in bundle[1].split(24)],bundle[2])
    assert abs(bg['legacy']-.5795968789452473)<1.e-7 and bg['foreground']==0
    save('summary/background.json',dict(legacy=bg['legacy'],foreground=bg['foreground']))
    eligible=read('summary/finite.json')['rows']
    for m,tag in [('dan','regular'),('er','regular'),('er','ml'),('sgd','regular'),('joint','regular'),('mib','regular'),('lwf','regular')]:
        for i in range(1,6):
            dest=P('private')/f'check_{m}_{tag}_{i}.json'
            flag=next(item for item in eligible if item['setting']=='seq-mmwhs' and item['tag']==tag and item['seed']==i and item['method']==m)
            if not flag['records'][-1].get('finite',False):
                log(event='invalid_archived_weight',m=m,seed=i);continue
            if not dest.exists():save(dest,score_class(m,i,tag,bundle))
            log(event='integrity',method=m,tag=tag,seed=i,peak=peak())
def repaired():
    bundle=to_device('class',3)
    for i in range(1,6):
        dest=P('private')/f'check_lwf_stable_{i}.json'
        if not dest.exists():save(dest,score_class('lwf',i,'stable',bundle))
        log(event='repaired_class',seed=i)
    del bundle
    organs=[to_device('organ',k) for k in range(4)]
    for i in range(1,6):
        dest=P('private')/f'organ_stable_{i}.json'
        if not dest.exists():save(dest,score_org(i,organs))
        log(event='repaired_organ',seed=i,peak=peak())
@torch.inference_mode()
def log_replay():
    # Only the four selected Organ-CL archive discrepancies. The final snapshot is fixed.
    evidence=read('summary/log_checks.json')['rows']
    groups={}
    organs=[to_device('organ',k) for k in range(4)]
    assert [len(v[2]) for v in organs]==[10,4,7,30]
    for m in ('gss','der','joint','dan'):
        group=[]
        for i in range(1,6):
            row=next(q for q in evidence if q['setting']=='seq-taskincre' and q['method']==m and q['seed']==i)
            assert row['test_seed_mismatches']==0
            net,model=restored('organ',m,i,3)
            scores=[]
            for k,(x,y,ends) in enumerate(organs):
                stats=[]
                for a in range(0,len(x),12):
                    z=(net if model is None else model)(x[a:a+12],k)
                    assert z.shape[1]==2 and torch.isfinite(z).all()
                    stats.append(counts_binary(z.argmax(1),y[a:a+12]))
                c=np.array(case_counts(torch.cat(stats),ends),dtype=np.float64)
                tp,p,g,n=c.T
                scores.append(float(50*np.mean((2*tp+1.e-5)/(p+g+1.e-5)+(2*(n-p-g+tp)+1.e-5)/(2*n-p-g+1.e-5))))
            score=float(np.mean(scores))
            group.append(dict(seed=i,latest=row['A']['latest'],evaluation=score,delta=score-row['A']['latest']))
            log(checked=m,seed=i,peak=peak(),delta=score-row['A']['latest'])
        groups[m]=group
    save('summary/replay.json',groups)
if os.environ['STEP']=='diagnose:archive':current()
elif os.environ['STEP']=='diagnose:replay':log_replay()
elif os.environ['STEP']=='diagnose:fixed':repaired()
else:raise RuntimeError('unexpected phase')
log(done=True)
