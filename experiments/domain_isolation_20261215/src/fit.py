"""Train independent branches. All decisions use only the branch's training and validation data."""
import time,sys,os,gc,math
from pathlib import Path
import torch
import torch.nn.functional as F
from record import (ROOT,STATE,SEEDS,NAMES,TRAIN,VALID,TEST,CASES,CONFIG,ACTIVE,BRANCH,
                    read,write,saved,statefile,emit,verify)

# The reference model resolves its vendor code and initialization relative to cwd.
src=Path(os.environ['SEQUENCE_PATH']).resolve()
sys.path.insert(0,str(src))
try:
    os.chdir(src)
    import run as core
finally:
    os.chdir(ROOT)
assert core.ROOT==src and core.FILES['domain'][1]==NAMES and core.SIZE==256

def fresh(i):
    torch.manual_seed(i)
    model=core.Model('D3',CONFIG['rank'],CONFIG['alpha']).cuda()
    names={k:p.numel() for k,p in model.named_parameters() if p.requires_grad}
    assert sum(p.numel() for p in model.parameters())==ACTIVE
    assert sum(names.values())==BRANCH
    assert sum(v for k,v in names.items() if k.startswith('head.'))==3925728
    assert sum(v for k,v in names.items() if '.qkv.' in k)==294912
    assert sum('.qkv.' in k for k in names)==48
    assert all(k.startswith('head.') or '.qkv.' in k for k in names)
    assert all(not bool(p.detach().ne(0).any()) for k,p in model.named_parameters()
               if '.qkv.up_' in k)
    return model

def restore_branch(net,i,t):
    r=torch.load(saved(i,t),map_location='cpu',weights_only=True)
    assert (r['seed'],r['stage'],r['name'])==(i,t,NAMES[t-1])
    assert len(r['delta'])==162 and sum(v.numel() for v in r['delta'].values())==BRANCH
    assert r['selected_epoch']==read(statefile(i,t))['selected_epoch']
    core.restore(net,r['delta'])

def fit(i,t):
    j=t-1
    start=time.monotonic()
    model=fresh(i)
    initial=core.delta(model)
    torch.manual_seed(i*1000+j)
    tr=core.Data('domain',j,'train')
    val=core.Data('domain',j,'val')
    assert tr.name==val.name==NAMES[j] and len(tr.x)==TRAIN[j] and len(val.x)==VALID[j]
    opt=core.optimization(model,CONFIG)
    sched=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=[27],gamma=.5)
    assert {id(p) for g in opt.param_groups for p in g['params']}=={id(p) for p in model.parameters() if p.requires_grad}
    torch.cuda.reset_peak_memory_stats()
    best=-math.inf
    history=[]
    steps=0
    emit(i,'start',stage=t)
    for epoch in range(1,51):
        tick=time.monotonic()
        model.train()
        loss_sum=0.
        for idx in torch.randperm(len(tr.x)).split(8):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=model(tr.x[idx])
            loss=F.binary_cross_entropy_with_logits(out[:,0].float(),tr.y[idx].float())
            if not bool(loss.isfinite()):raise FloatingPointError('nonfinite loss')
            loss.backward()
            if not steps:
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                gs={k:p.grad for k,p in model.named_parameters() if p.grad is not None}
                assert all(bool(z.isfinite().all()) for z in gs.values())
                for token in ('.qkv.','head.'):
                    assert any(bool(g.ne(0).any()) for k,g in gs.items() if token in k)
                emit(i,'first',stage=t,loss=loss.item())
            opt.step()
            steps+=1
            loss_sum+=loss.item()
        score=core.evaluate(model,val,2,[1],8)['score']
        assert score is not None and math.isfinite(score)
        if score>best:
            best=score
            chosen=epoch
            selection=core.delta(model)
        secs=time.monotonic()-tick
        history.append([epoch,loss_sum,score,secs])
        sched.step()
        emit(i,'epoch',stage=t,epoch=epoch,loss_sum=loss_sum,val=score,steps=steps,
             seconds=secs,peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
    assert sched.last_epoch==50 and steps==50*math.ceil(TRAIN[j]/8)
    assert set(initial)==set(selection) and len(selection)==162
    for token in ('.qkv.','head.'):
        assert any(not torch.equal(initial[k],v) for k,v in selection.items() if token in k)
    core.restore(model,selection)
    checked=core.evaluate(model,val,2,[1],8)['score']
    rec=dict(seed=i,stage=t,name=NAMES[j],selected_epoch=chosen,val=best,validated=checked,
             history=history,steps=steps,train_slices=len(tr.x),val_slices=len(val.x),
             total_params=ACTIVE+j*BRANCH,active_params=ACTIVE,trainable_params=BRANCH,adapter_params=294912,
             elapsed_seconds=time.monotonic()-start,peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
    verify(rec,i,t)
    path=saved(i,t)
    path.parent.mkdir(exist_ok=True)
    core.save(path,dict(seed=i,stage=t,name=NAMES[j],selected_epoch=chosen,delta=selection))
    write(statefile(i,t),rec)
    emit(i,'trained',stage=t,epoch=chosen,val=best,steps=steps,seconds=rec['elapsed_seconds'])

@torch.inference_mode()
def evaluate(i):
    # Replay successive collections of sealed branches. Only a seen ID may be selected.
    net=fresh(i).eval()
    test=[core.Data('domain',j,'test') for j in range(6)]
    assert tuple(len(z.x) for z in test)==TEST and tuple(len(z.blocks) for z in test)==CASES
    store={}
    original={}
    records=[]
    for t in range(1,7):
        store[NAMES[t-1]]=t
        row=[]
        for data in test[:t]:
            ident=store[data.name]
            assert ident<=t
            restore_branch(net,i,ident)
            masks=[]
            def capture(module,args,out):
                masks.append(out[:,0].gt(0))
            hook=net.register_forward_hook(capture)
            try:
                s=core.evaluate(net,data,2,[1],8)
            finally:
                hook.remove()
            pred=torch.cat(masks,0).cpu()
            assert tuple(pred.shape)==(TEST[ident-1],256,256)
            per=[item[0] for item in s['blocks']]
            assert len(per)==CASES[ident-1] and all(v is not None and 0<=v<=1 for v in per)
            assert abs(s['score']-sum(per)/len(per))<1.e-7
            if t==ident:original[ident]=(pred,per)
            ref,diag=original[ident]
            errors=int(torch.count_nonzero(pred!=ref))
            gap=max(abs(v-u) for v,u in zip(per,diag))
            row.append(dict(stage=t,route=ident,score=s['score'],values=per,
                            changed_pixels=errors,max_case_gap=gap,pixels=pred.numel()))
        records.append(row)
        emit(i,'evaluated',stage=t,changed=sum(v['changed_pixels'] for v in row))
    write(ROOT/'private'/f'r{i}.json',dict(seed=i,records=records,complete=True))

def main():
    i=int(os.environ['TRIAL'])
    assert i in SEEDS
    assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
    assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(.13)
    emit(i,'ready',version=str(torch.__version__),gpu=torch.cuda.get_device_name())
    for t in range(1,7):
        q=statefile(i,t)
        if q.is_file():
            verify(read(q),i,t)
            assert saved(i,t).is_file()
            emit(i,'reuse',stage=t)
        else:
            fit(i,t)
        gc.collect()
        torch.cuda.empty_cache()
    if not (ROOT/'private'/f'r{i}.json').is_file():
        evaluate(i)
    emit(i,'complete',stages=6,tests=21)

if __name__=='__main__':
    main()
