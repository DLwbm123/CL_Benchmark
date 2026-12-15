"""Budget-matched sequential and replay runs. No test files are read during selection."""
import time,sys,os,gc,math
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from record import (ROOT,SEEDS,NAMES,ORDER,TRAIN,VALID,TEST,CASES,STEPS,ARMS,
                    read,write,saved,statefile,emit,verify,tag)
from bank import Bank
sys.path.insert(0,str(Path(os.environ['ROOT_PATH'])/'experiments/20261212_four/src'))
import engine as base
assert tuple(base.NAMES[j-1] for j in ORDER)==NAMES
SEQ=Path(os.environ['SEQUENCE_PATH'])
def split(j,which):
    x,y,ends=base.load('domain',ORDER[j]-1,which)
    assert len(x)=={'train':TRAIN,'val':VALID,'test':TEST}[which][j]
    assert y.min()==0 and y.max()==1 and len(ends)=={'train':(18,18,11,7,7,7),'val':(4,4,3,2,2,2),'test':CASES}[which][j]
    x,y=base.tensor_to(x,y)
    return x,y,ends

@torch.inference_mode()
def score(net,part):
    net.eval()
    x,y,ends=part
    totals=[]
    finite=torch.ones((),device='cuda',dtype=torch.bool)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for lo,hi in zip([0]+ends,ends):
            for k in range(lo,hi,8):
                end=min(k+8,hi)
                pred=net(x[k:end])
                finite.logical_and_(torch.isfinite(pred).all())
                totals.append(base.counts_binary(pred.argmax(1),y[k:end]))
    assert bool(finite)
    counts=base.case_counts(torch.cat(totals),ends)
    case=[2*tp/(pos+gt) for tp,pos,gt,n in counts]
    return sum(case)/len(case),counts
def snap(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}

def restore(net,i,arm,t):
    item=torch.load(saved(i,arm,t),map_location='cpu',weights_only=True)
    assert (item['seed'],item['arm'],item['stage'])==(i,tag(arm,t),t)
    net.load_state_dict(item['model'],strict=True)
    base.finite(net)
    if t:
        r=read(statefile(i,arm,t))
        verify(r,i,arm,t)
        assert r['selected_epoch']==item['selected_epoch']
        assert r['selected_bn']==int(net.bn1.num_batches_tracked)
    return item['bank']

def archive(i):
    return SEQ/('main' if i<4 else 'added')/f's{i}_D4'

def batches(generator,n,j,bank):
    for ids in torch.randperm(n,generator=generator).split(8):
        indices=ids.tolist()
        yield indices if bank is None else bank.extend(indices,j)

def fit(i,arm,t,net,buffer):
    j=t-1
    key=tag(arm,t)
    begin=time.monotonic()
    torch.backends.cudnn.deterministic=True
    bank=Bank(i,buffer) if t==1 or arm=='R1' else None
    if bank is not None:assert bank.seen==50*sum(TRAIN[:j])
    x,y,_=split(j,'train')
    val=split(j,'val')
    if bank is not None:x,y=bank.begin(x,y)
    generator=torch.Generator().manual_seed(i*1000+j)
    params=sum(z.numel() for z in net.parameters())
    assert params==2915808 and all(z.requires_grad for z in net.parameters())
    first_bn=int(net.bn1.num_batches_tracked)
    extra=8 if t>1 and bank is not None else 0
    step=base.Step(net,F.cross_entropy,8+extra,amp=True)
    best=-math.inf
    updates=0;history=[];current=0
    torch.cuda.reset_peak_memory_stats()
    emit(i,'start',arm=key,stage=t)
    for epoch in range(1,51):
        tick=time.monotonic()
        net.train()
        # The existing step keeps the step size on GPU. Map 80/150 to 27/50.
        step.lr(0 if epoch<=27 else 80)
        sums=torch.zeros((),device='cuda')
        series=list(batches(generator,TRAIN[j],j,bank))
        assert len(series)==math.ceil(TRAIN[j]/8)
        for xb,yb,_ in base.indexed(x,y,series):
            loss=step(xb,yb)
            sums.add_(loss)
            if not updates:
                assert bool(loss.isfinite())
                assert all(p.grad is not None and bool(p.grad.isfinite().all()) for p in net.parameters())
                assert bool(net.last.weight.grad.ne(0).any())
                emit(i,'first',arm=key,stage=t,loss=loss.item(),samples=len(xb))
            updates+=1
            current+=len(xb)-extra
        loss_sum=float(sums)
        if not math.isfinite(loss_sum):raise FloatingPointError((i,arm,t,epoch))
        assert current==epoch*TRAIN[j] and int(net.bn1.num_batches_tracked)==first_bn+updates
        validation,_=score(net,val)
        assert math.isfinite(validation)
        if validation>best:
            base.finite(net)
            best=validation;bestepoch=epoch;pick=snap(net)
        secs=time.monotonic()-tick
        history.append([epoch,loss_sum,validation,secs])
        emit(i,'epoch',arm=key,stage=t,epoch=epoch,seconds=secs,val=validation,
             loss=loss_sum/len(series),steps=updates,peak_mib=base.peak())
    step.clear()
    assert updates==STEPS[j] and current==50*TRAIN[j]
    net.load_state_dict(pick,strict=True)
    checked,_=score(net,val)
    replay=old=0;origin=[];future=None
    if bank is not None:
        assert bank.seen==50*sum(TRAIN[:t])
        replay=bank.draws;old=bank.old;origin=bank.origins(j)
        if t>1:
            ref=read(archive(i)/'summary.json')['stages'][t-2]
            assert (ref['stage'],ref['name'],ref['steps'])==(t,NAMES[j],updates)
            assert ref['replay_draws']==replay and ref['replay_unique_by_origin']==origin
            assert 0<old<=replay
        if t<6:future=bank.finish(x,y)
    r=dict(seed=i,arm=key,stage=t,name=NAMES[j],selected_epoch=bestepoch,
           val=best,validated=checked,history=history,train_slices=TRAIN[j],val_slices=VALID[j],
           params=params,steps=updates,current=current,replay=replay,old_draws=old,
           origins=origin,selected_bn=int(net.bn1.num_batches_tracked),start_bn=first_bn,
           elapsed_seconds=time.monotonic()-begin,peak_mib=base.peak())
    verify(r,i,arm,t)
    base.save_torch(saved(i,arm,t),dict(seed=i,arm=key,stage=t,selected_epoch=bestepoch,
                                    model=pick,bank=future))
    write(statefile(i,arm,t),r)
    emit(i,'trained',arm=key,stage=t,epoch=bestepoch,steps=updates,val=best,seconds=r['elapsed_seconds'])

def train(i):
    net=base.prepare_net(i)
    assert int(net.bn1.num_batches_tracked)==0
    saved(i,'R0',0).parent.mkdir(exist_ok=True)
    if not saved(i,'R0',0).exists():
        base.save_torch(saved(i,'R0',0),dict(seed=i,arm='S',stage=0,model=snap(net),bank=None))
    for arm in ARMS:
        for t in range(1 if arm=='R0' else 2,7):
            if statefile(i,arm,t).exists():
                restore(net,i,arm,t)
                emit(i,'reuse',arm=tag(arm,t),stage=t)
                continue
            memory=restore(net,i,arm,t-1)
            if arm=='R0':memory=None
            if arm=='R1':assert memory is not None
            fit(i,arm,t,net,memory)
            del memory
            gc.collect()
            torch.cuda.empty_cache()
    assert all(statefile(i,k,t).exists() for k in ARMS for t in range(1,7))

def evaluate(i):
    net=base.prepare_net(i)
    answers={}
    tests=[split(j,'test') for j in range(6)]
    for arm in ARMS:
        matrix=[]
        for t in range(7):
            restore(net,i,arm,t)
            bn=int(net.bn1.num_batches_tracked)
            if t:
                repeat,_=score(net,split(t-1,'val'))
                assert abs(repeat-read(statefile(i,arm,t))['val'])<1.e-6
            matrix.append([score(net,data)[1] for data in tests])
            assert int(net.bn1.num_batches_tracked)==bn
            emit(i,'evaluated',arm=arm,stage=t)
        answers[arm]=matrix
    assert answers['R0'][:2]==answers['R1'][:2]
    write(ROOT/'private'/f'r{i}.json',dict(seed=i,complete=True,results=answers))

def main():
    i=int(os.environ['TRIAL'])
    assert i in SEEDS and torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
    torch.cuda.set_per_process_memory_fraction(.17)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    emit(i,'ready',version=str(torch.__version__),gpu=torch.cuda.get_device_name())
    train(i)
    gc.collect()
    torch.cuda.empty_cache()
    if not (ROOT/'private'/f'r{i}.json').exists():evaluate(i)
    emit(i,'complete',stages=11,tests=84)

if __name__=='__main__':main()
