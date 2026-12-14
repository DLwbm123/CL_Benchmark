"""Finish LGKD's two missing protected replicas with the benchmark's own updates."""
from argparse import Namespace
from pathlib import Path
import os, time, re, math, gc
import torch
from torch.utils.data import DataLoader
from workspace_io import W, STATE, read, write, load, emit, init, SEEDS
import core
from core import SequentialMMWHS as Dataset, h5py, np
from models.lgkd import Lgkd, get_parser

ARCHIVE=core.e/'20261026/runs'
FRESH={1:(1,2),2:(2,)}
LIMITS=(4,6,8)
SLICES=1500
NAMES=('myo_lv_la','ra_rv','ao_pa')

def original(seed):
    return ARCHIVE/f'lgkd_s{seed}'

def choice(seed,t):
    if t in FRESH.get(seed,()):
        return W/'weights'/f'c{seed}'/f'T{t}_latest.pth'
    return original(seed)/'checkpoints'/f'T{t}_latest.pth'

def checked(seed,t):
    snap=load(choice(seed,t))
    assert snap['format']=='medical-cl-v1' and snap['method']=='lgkd'
    a=snap['config']
    for k,v in dict(model='lgkd',dataset='seq-mmwhs',baseline_size='mid',seed=seed,
                    n_epochs=150,lr=.008,batch_size=8,lr_decay_epoch=80,lr_decay_rate=.5,
                    multihead=False,pseudo_label=False,mib=False,lgkd_previous_weight=5.,
                    lgkd_novel_weight=1.,lgkd_teacher_scale=1.).items():
        assert a[k]==v,(seed,t,k,a[k])
    if t: assert a['lgkd_grad_clip']==1.
    assert snap['scheduler']['last_epoch']==150
    assert len(snap['optimizer']['param_groups'])==1
    opt=snap['optimizer']['param_groups'][0]
    assert opt['momentum']==opt['weight_decay']==0 and opt['lr']==.004
    state=snap['model']
    core.validate_sd(state)
    ex=state['_extra_state']
    assert not ex['task_open'] and ex['current_task']==t+1
    stats=ex['knowledge'].get('guard_stats',{'steps':0,'clipped':0,'peak_preclip_norm':0.})
    assert stats['steps']==t*28200 and 0<=stats['clipped']<=stats['steps']
    assert math.isfinite(stats['peak_preclip_norm'])
    assert int(state['net.seen_classes'])==int(state['teacher.seen_classes'])==LIMITS[t]
    return snap

def restore(seed,t):
    a=dict(checked(seed,t)['config'])
    defaults={x.dest:x.default for x in get_parser()._actions if x.dest not in a}
    args=Namespace(**dict(defaults,**a))
    args.lgkd_grad_clip=1.
    args.GPU_ids='0'
    args.output_folder=str(W/'weights'/f'c{seed}')
    args.base_dir=str(W)
    args.name=f'r{seed}'
    args.test_only=False
    core.seed_all(seed)
    model=Lgkd(Dataset.get_backbone(args),Dataset.get_loss(),args,None)
    model.load_network(str(choice(seed,t)),model.net,strict=True)
    assert model.current_task==t+1 and not model.task_open and not model.teacher.training
    assert all(not p.requires_grad for p in model.teacher.parameters())
    return model

def reconstruct_order():
    # One iterator seed per validation loader. A shuffled train iterator also draws
    # a local sampler seed, independent of batch grouping and the number of workers.
    validation=DataLoader(range(1),batch_size=1,shuffle=False,num_workers=0)
    train=DataLoader(range(SLICES),batch_size=SLICES,shuffle=True,num_workers=0)
    def skip_validation():
        for _ in range(3): iter(validation)
    skip_validation()
    order=[]
    for _ in range(3):
        permutations=torch.stack([next(iter(train)) for _ in range(150)])
        assert permutations.shape==(150,1500)
        assert torch.equal(permutations.sort(1).values,torch.arange(SLICES).expand(150,-1))
        order.append(permutations)
        skip_validation()
    return order

def training_data(t):
    with h5py.File(core.base/'data'/'MMWHS'/(NAMES[t]+'.h5'),'r') as h:
        x=h['train_images'][...]
        y=h['train_labels'][...]
        assert x.shape==y.shape==(256,256,SLICES) and np.isfinite(x).all()
        assert x.dtype==np.float32 and np.issubdtype(y.dtype,np.integer)
        assert np.array_equal(h['patient_info_train'][...]+1,np.arange(100,1501,100))
        assert set(np.unique(y))=={0,1,2}
    y=np.where(y>0,y+(3 if t==1 else 5),0).astype(np.int64)
    images=torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).unsqueeze(1).cuda()
    targets=torch.from_numpy(np.ascontiguousarray(y.transpose(2,0,1))).cuda()
    return images,targets

def fit(model,seed,t,order):
    x,y=training_data(t)
    initial=model.guard_stats['steps']
    assert initial==(t-1)*28200 and model.current_task==t and not model.task_open
    model.cuda()
    model.net.train()
    model.begin_task(Dataset)
    assert model.gradient_clip_max_norm==1. and not model.teacher.training
    assert model.old_count==(4 if t==1 else 6) and model.new_count==2
    for group in model.opt.param_groups:group['lr']=.008
    model.scheduler=torch.optim.lr_scheduler.StepLR(model.opt,step_size=80,gamma=.5,last_epoch=-1)
    start=time.monotonic()
    history=[]
    torch.cuda.reset_peak_memory_stats()
    for epoch,permutation in enumerate(order,1):
        lr=model.opt.param_groups[0]['lr']
        assert lr==(.008 if epoch<=80 else .004)
        start_epoch=time.monotonic()
        total=0.
        for step,idx in enumerate(permutation.cuda().split(8),1):
            images=x[idx];labels=y[idx]
            loss=model.observe(images,labels,images)
            assert math.isfinite(loss)
            total+=loss*len(idx)
            if step==10 and epoch==1:
                emit(event='step10',seed=seed,stage=t+1,loss=loss,clip_steps=model.guard_stats['steps'])
        assert step==188 and model.guard_stats['steps']==initial+epoch*188
        assert all(p.grad is None for p in model.teacher.parameters())
        model.scheduler.step()
        secs=time.monotonic()-start_epoch
        history.append([epoch,total/SLICES,lr,secs])
        if epoch in (1,2,81) or epoch%5==0:
            emit(event='epoch',seed=seed,stage=t+1,epoch=epoch,loss=total/SLICES,
                 lr=lr,steps=epoch*188,seconds=secs,elapsed=time.monotonic()-start,
                 peak_mib=int(torch.cuda.max_memory_reserved()/2**20))
    assert len(history)==150 and model.scheduler.last_epoch==150
    model.end_task(Dataset)
    assert model.current_task==t+1 and not model.task_open
    assert model.guard_stats['steps']==t*28200
    core.validate_sd(model.state_dict())
    path=choice(seed,t)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.parent/f'T{t}_part.pth'
    model.save_network(model.net,str(path.parent),t,'part')
    tmp.replace(path)
    checked(seed,t)
    report=dict(seed=seed,stage=t+1,steps=28200,epochs=150,history=history,
                guard=dict(model.guard_stats),seconds=time.monotonic()-start)
    write(STATE/f'c{seed}_{t+1}.json',report)
    emit(event='stage_done',seed=seed,stage=t+1,guard=model.guard_stats,seconds=report['seconds'])

def run():
    init()
    torch.set_num_threads(4)
    for seed in SEEDS:
        for t in range(3):
            if t not in FRESH.get(seed,()):checked(seed,t)
    for seed in (2,1):
        t0=FRESH[seed][0]
        model=restore(seed,t0-1)
        order=reconstruct_order()
        for t in FRESH[seed]:
            rec=STATE/f'c{seed}_{t+1}.json'
            if rec.exists():
                assert read(rec)['steps']==28200
                model=restore(seed,t)
                emit(event='restored',seed=seed,stage=t+1)
            else:
                fit(model,seed,t,order[t])
        del model,order
        gc.collect();torch.cuda.empty_cache()
    for seed in SEEDS:
        for t in range(3):checked(seed,t)
    write(STATE/'c_train.json',dict(complete=True,seeds=SEEDS,new_stages=3,new_epochs=450,steps=84600))
    emit(event='complete',stages=3)

if __name__=='__main__':
    run()
