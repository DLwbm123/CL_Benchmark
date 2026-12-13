"""Read-only two-factor decomposition using old-class validation Dice. No training or selection."""
from statistics import mean
import os,time
from core import torch,P,read,save,emit,restore,seed_all,OFFSETS,LIMITS,validate_sd
from validation_only import val_data,frozen
from search_spec import FIXED
PAIRS=((0,1),(1,2),(0,2))
def weights(key,i,t):
    if key!='CE' or not t:return frozen('F' if key=='CE' else key,i,t)
    sd=torch.load(P('weights')/f'{i}_{t+1}_ce/latest.pt',map_location='cpu',weights_only=True)
    validate_sd(sd)
    assert int(sd['bn1.num_batches_tracked'])==28201*(t+1)
    return sd
def movement(sd0,sd1,s,t):
    assert sd0.keys()==sd1.keys() and (s,t) in PAIRS
    begin,end=LIMITS[s],LIMITS[t]
    rows=(sd1['last.weight'].double()-sd0['last.weight'].double()).flatten(1).norm(dim=1).tolist()
    assert len(rows)==8
    names=[k for k,v in sd0.items() if v.ndim==4 and k!='last.weight']
    up=[k for k in names if k.startswith('up_residual_conv')]
    down=[k for k in names if k not in up]
    affine=[k for k in sd0 if k.endswith(('.weight','.bias')) and sd0[k].ndim==1]
    buffers=[k for k in sd0 if k.endswith(('running_mean','running_var'))]
    assert len(up)==9 and len(down)==10 and len(affine)==len(buffers)==26
    assert sum(sd0[k].numel() for k in down)==1548576
    assert sum(sd0[k].numel() for k in up)==1354752
    assert sum(sd0[k].numel() for k in affine)==3200
    def norm(keys,relative):
        delta=sum(float((sd1[k].double()-sd0[k].double()).square().sum()) for k in keys)
        den=sum(float(sd0[k].double().square().sum()) for k in keys) if relative else 1.
        return (delta/den)**.5
    return dict(row_l2=rows,background=rows[0],old=mean(rows[1:begin]),new=mean(rows[begin:end]),
                encoder_relative=norm(down,True),decoder_relative=norm(up,True),
                bn_affine=norm(affine,False),bn_buffer=norm(buffers,False))

def components(d):
    original,up,head,last=d
    u=((up-original)+(last-head))/2
    h=((head-original)+(last-up))/2
    assert abs(u+h-(last-original))<1e-8 and all(0<=v<=100.00001 for v in d)
    return dict(before=original,only_upstream=up,only_head=head,after=last,upstream=u,head=h,
                change=last-original,interaction=last-up-head+original)

def dice(pred,labels,t,n=2):
    assert pred.shape[0]==4 and pred.shape[1:]==labels.shape
    prediction=pred.reshape(4,n,-1)
    truth=labels.reshape(n,-1)
    scores=[]
    for k in range(1,LIMITS[t]-OFFSETS[t]):
        z=prediction==(k+OFFSETS[t]);y=truth==k
        denom=y.sum(1)
        assert bool((denom>0).all())
        scores.append((200.*(z&y).sum(2).double()/(z.sum(2)+denom)).mean(1))
    return torch.stack(scores,dim=1)
@torch.inference_mode()
def run_one(key,i,data):
    seed_all(i)
    checkpoints=[weights(key,i,t) for t in range(3)]
    nets=[restore('gpm',t,q) for t,q in enumerate(checkpoints)]
    cells={p:[] for p in PAIRS}
    for task,(x,y) in enumerate(data[:2]):
        stacks={p:[] for p in PAIRS if p[0]>=task}
        active={(a,b) for s,t in stacks for a in (s,t) for b in (s,t)}
        for left in range(0,len(x),12):
            inputs=x[left:left+12]
            h={t:nets[t].features(inputs) for t in range(task,3)}
            predictions={}
            for a,b in sorted(active):
                z=nets[b].last(h[a])
                assert z.shape==(len(inputs),8,256,256) and bool(z.isfinite().all())
                if a==b and not left:
                    assert torch.allclose(z,nets[a](inputs,task),atol=1e-6,rtol=1e-6)
                predictions[a,b]=z.argmax(1).byte()
            for s,t in stacks:
                stacks[s,t].append(torch.stack([predictions[p] for p in ((s,s),(t,s),(s,t),(t,t))]))
            for net in nets:net.act.clear()
            del h,predictions
        for p,items in stacks.items():
            cells[p].append(dice(torch.cat(items,1),y,task).cpu())
    result=[]
    for s,t in PAIRS:
        d=torch.cat(cells[s,t],1)
        assert d.shape==(4,LIMITS[s]-1)
        parts=components(d.mean(1).tolist())
        shift=movement(checkpoints[s],checkpoints[t],s,t)
        result.append(dict(setting=key,seed=i,first=s+1,last=t+1,classes=d.shape[1],
                           scores=parts,movement=shift))
    assert abs(result[0]['scores']['before']-result[2]['scores']['before'])<1e-8
    return result

def main():
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.32)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    lock=read('state/selection_lock.json')['decision']
    keys=['CE']+lock['final']
    assert tuple(keys[1:5])==FIXED and 5<=len(keys)<=7 and lock['selection_split']=='val'
    assert read('state/search_finished.json')['complete'] and P('state/heldout.json').exists()
    assert time.time()<float(P('state/start').read_text())+22*3600-450
    emit(split='old_validation',settings=keys)
    data=val_data()
    records=[]
    for i in range(1,6):
        for key in keys:
            q=P('state')/f'transition_{key}_{i}.json'
            if not q.exists():save(q,run_one(key,i,data))
            r=read(q)
            assert len(r)==3 and all(z['seed']==i and z['setting']==key for z in r)
            records+=r
            emit(setting=key,seed=i,finished=len(records)//3)
    for i in range(1,6):
        start=[v['scores']['before'] for v in records if v['seed']==i and v['first']==1]
        assert len(start)==2*len(keys) and max(start)-min(start)<1e-8
    save('state/transitions.json',dict(split='val',settings=keys,records=records))
    emit(complete=True,count=len(records))

if __name__=='__main__':main()
