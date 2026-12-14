"""Continue the archived cumulative expansion from the second selected domain."""
import sys, os, time, math, gc
from pathlib import Path
import torch
import torch.nn.functional as F
from workspace_io import W, STATE, read, write, load, emit, init, SEEDS

source = Path(os.environ['SEQUENCE_PATH']).resolve()
# Original worker resolves the vendor package and initialization relative to its cwd.
sys.path.insert(0, str(source))
try:
    os.chdir(source)
    import extra as legacy
    core = legacy.core
finally:
    os.chdir(W)
assert core.ROOT == source
path = source / 'extension_plan.json'
plan = [c for lane in read(path)['D6'].values() for c in lane if not c.get('test')]
assert sorted(c['seed'] for c in plan)==list(SEEDS)
def config(seed):
    cfg=next(c for c in plan if c['seed']==seed)
    for key, val in dict(method='D6', epochs=50, stages=6, rank=8, alpha=16, batch=8,
                         eval_batch=8, encoder_lr=1e-4, head_lr=3e-4, weight_decay=.01).items():
        assert cfg[key]==val
    assert not cfg.get('max_steps') and cfg['output']==f'extensions/s{seed}_D6'
    return cfg

def saved(cfg,t):
    root=source/cfg['output'] if t<=2 else W/'weights'/f"d{cfg['seed']}"
    return root/f's{t:02d}.pt'

def phase_path(cfg,t):
    return STATE/f"d{cfg['seed']}_{t}.json"

def snapshot(cfg,t):
    item=load(saved(cfg,t))
    assert item['stage']==t and item['replay'] is None
    z=item['delta']
    assert all(torch.isfinite(p).all() for p in z.values())
    return z

def previous_weights(previous):
    return {k.replace('.qkv.', '.qkv.base.',1):v for k,v in previous.items() if '.qkv.' in k}

def compare_old(previous,current,t):
    old=previous_weights(previous)
    assert len(old)==48*(t-1)
    assert all(torch.equal(current[k],v) for k,v in old.items())
    assert len([k for k in current if '.qkv.' in k])==48*t

def network(cfg):
    torch.manual_seed(cfg['seed'])
    return core.Model('D3',cfg['rank'],cfg['alpha']).cuda()

def expand(model,cfg):
    # A frozen leaf can still have a gradient from the last step of the old optimizer.
    # Clear that old gradient before nesting the previous Q/V module in a new wrapper.
    for block in model.encoder.blocks:
        block.attn.qkv.zero_grad(set_to_none=True)
    legacy.expand(model,cfg)
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)

def inspect_anchor(cfg):
    seed=cfg['seed']
    a=snapshot(cfg,1)
    anchor=load(source/cfg['anchor']/'s01.pt')['delta']
    assert anchor.keys()==a.keys() and all(torch.equal(a[k],anchor[k]) for k in a)
    b=snapshot(cfg,2)
    compare_old(a,b,2)
    log=source/cfg['output']/'run.log'
    import json
    events=[json.loads(l) for l in log.read_text().splitlines() if l.startswith('{"event":')]
    history=[r for r in events if r['event']=='epoch' and r['stage']==2]
    assert [r['epoch'] for r in history]==list(range(1,51))
    r,=[r for r in events if r['event']=='stage_done' and r['stage']==2]
    best=max(history,key=lambda e:e['val'])
    assert best['epoch']==r['selected_epoch'] and best['val']==r['val']
    assert r['steps']==50*math.ceil(r['train_slices']/8)
    model=network(cfg)
    legacy.load_delta(model,a)
    expand(model,cfg)
    legacy.load_delta(model,b)
    validation=core.Data('domain',1,'val')
    check=core.evaluate(model,validation,2,[1],cfg['eval_batch'])['score']
    assert abs(check-r['val'])<1e-5,(check,r['val'])
    emit(event='verified',seed=seed,stage=2,val=check,archived_val=r['val'])
    write(phase_path(cfg,2),dict(**r,verified_val=check))
    return model,b

def fit(model,cfg,stage,old):
    t=stage+1
    seed=cfg['seed']
    torch.manual_seed(seed*1000+stage)
    start=time.monotonic()
    data=core.Data('domain',stage,'train')
    val=core.Data('domain',stage,'val')
    model.eval()
    with torch.no_grad():
        before=model(data.x[:1])
        expand(model,cfg)
        diff=(model(data.x[:1])-before).abs().max().item()
        assert math.isfinite(diff) and diff<=1e-5,diff
    trainable=[p for p in model.parameters() if p.requires_grad]
    total=sum(p.numel() for p in model.parameters())
    assert total==91081264+294912*stage and sum(p.numel() for p in trainable)==4220640
    assert not any(p.requires_grad for k,p in model.named_parameters() if '.qkv.base.' in k)
    opt=core.optimization(model,cfg)
    sched=torch.optim.lr_scheduler.MultiStepLR(opt,milestones=[27],gamma=.5)
    best=-math.inf
    best_epoch=0
    steps=0
    history=[]
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,51):
        model.train()
        begin=time.monotonic()
        cost=0.
        order=torch.randperm(len(data.x))
        for ids in order.split(8):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=model(data.x[ids])
            loss=F.binary_cross_entropy_with_logits(logits[:,0].float(),data.y[ids].float())
            if not bool(loss.isfinite()):raise FloatingPointError('nonfinite loss')
            loss.backward()
            if steps==0:
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                grads=[p.grad for p in trainable if p.grad is not None]
                assert grads and all(bool(g.isfinite().all()) for g in grads)
                emit(event='first_step',seed=seed,stage=t,loss=loss.item(),zero_branch_error=diff,
                     train_slices=len(data.x),val_slices=len(val.x),total=total)
            opt.step()
            cost+=loss.detach().item()
            steps+=1
        score=core.evaluate(model,val,2,[1],8)['score']
        assert score is not None and math.isfinite(score)
        if score>best:
            best=score
            best_epoch=epoch
            selection=legacy.save_delta(model)
        seconds=time.monotonic()-begin
        history.append([epoch,cost,score,seconds])
        emit(event='epoch',seed=seed,stage=t,epoch=epoch,sum_loss=cost,val=score,steps=steps,seconds=seconds)
        sched.step()
    assert steps==50*math.ceil(len(data.x)/8)
    compare_old(old,selection,t)
    compare_old(old,legacy.save_delta(model),t)
    legacy.load_delta(model,selection)
    assert all(any(bool(layer.weight.ne(0).any()) for layer in (b.attn.qkv.up_q,b.attn.qkv.up_v))
               for b in model.encoder.blocks)
    rec=dict(stage=t,seed=seed,name=data.name,selected_epoch=best_epoch,val=best,steps=steps,
             elapsed_seconds=time.monotonic()-start,gpu_peak_mib=round(torch.cuda.max_memory_allocated()/2**20,1),
             train_slices=len(data.x),val_slices=len(val.x),total_params=total,trainable_params=4220640,
             frozen_tensors_checked=48*stage,zero_branch_error=diff,history=history)
    core.save(saved(cfg,t),dict(delta=selection,stage=t,replay=None))
    write(phase_path(cfg,t),rec)
    emit(event='stage_done',seed=seed,stage=t,selected_epoch=best_epoch,val=best,steps=steps)
    return selection

def run():
    init()
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_bf16_supported()
    for i in SEEDS:
        cfg=config(i)
        saved(cfg,3).parent.mkdir(exist_ok=True,parents=True)
        model,prior=inspect_anchor(cfg)
        for t in range(3,7):
            if phase_path(cfg,t).is_file():
                rec=read(phase_path(cfg,t))
                assert rec['stage']==t and rec['seed']==i and len(rec['history'])==50
                expand(model,cfg)
                current=snapshot(cfg,t)
                compare_old(prior,current,t)
                legacy.load_delta(model,current)
                prior=current
                emit(event='restored',seed=i,stage=t)
            else:
                prior=fit(model,cfg,t-1,prior)
            torch.cuda.empty_cache()
        del prior,model
        gc.collect()
        torch.cuda.empty_cache()
    write(STATE/'d_train.json',dict(complete=True,seeds=SEEDS,new_stages=20,new_epochs=1000))
    emit(event='complete',stages=20)
if __name__=='__main__':
    run()
