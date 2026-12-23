"""From-scratch training of one seed. This process has access only to train and validation splits."""
from pooled import *
init()
seed=int(os.environ['DRAW_ID'])
assert seed in C['seeds'] and read('state/checks.done')['verified']
assert not done(seed).exists() and not P('state/locked.json').exists()
net=model(seed).train()
x,y=pool()
val=dataset('val')
path=P(f'weights/resume_{seed}.pt')
private=P(f'private/trace_{seed}.json')
trace=[];raws=[];best=-1.;picked=0;best_model=None
if path.exists():
    prior=torch.load(path,map_location='cpu',weights_only=True)
    assert prior['seed']==seed and prior['settings']==C
    net.load_state_dict(prior['model'],strict=True)
    best_model=prior['best_model']
    best=prior['best']
    picked=prior['picked']
    trace=prior['trace'];raws=prior['counts']
    del prior
    assert len(trace)==len(raws) and 0<picked<=len(trace)
    log(resumed=len(trace),seed=seed)
first_epoch=len(trace)
counters(net,first_epoch*284)
step=Step(net,ce,8)
start=time.time()
for ep in range(first_epoch,150):
    net.train()
    step.lr(ep)
    epoch=ep+1
    lr=.008 if epoch<=80 else .004
    assert abs(float(step.lr_tensor)-lr)<1.e-8
    chunks=batches(seed,ep)
    running=torch.zeros((),device='cuda')
    for xb,yb,_ in indexed(x,y,chunks):running.add_(step(xb,yb)*len(xb))
    loss=float(running)/2266
    if not math.isfinite(loss):raise FloatingPointError(epoch)
    score_val,sites,raw=score(net,val)
    assert int(net.bn1.num_batches_tracked)==epoch*284
    if score_val>best:
        picked=epoch;best=score_val
        best_model=copy_model(net)
    elapsed=time.time()-start
    trace.append(dict(epoch=epoch,updates=epoch*284,lr=lr,loss=loss,validation=score_val))
    raws.append(raw)
    info=dict(seed=seed,epoch=epoch,steps=epoch*284,elapsed=round(elapsed,2),seconds_per_epoch=round(elapsed/(epoch-first_epoch),3),train_loss=round(loss,7),current_val=round(score_val,4),chosen=picked,best_val=round(best,4),peak_mib=peak(),time=time.time())
    log(**info);save(f'state/current_{seed}.json',info)
    if epoch%10==0:
        finite(net);counters(net,epoch*284)
        save_torch(path,dict(seed=seed,settings=C,model=net.state_dict(),best_model=best_model,best=best,picked=picked,trace=trace,counts=raws))
step.clear()
finite(net);counters(net,42600)
assert len(trace)==150 and picked==max(trace,key=lambda row:row['validation'])['epoch']
save_torch(checkpoint(seed,'last'),net.state_dict())
save_torch(checkpoint(seed,'validation'),best_model)
save(private,dict(seed=seed,trace=trace,counts=raws))
for mode,epoch in [('last',150),('validation',picked)]:
    load_weight(net,checkpoint(seed,mode),284*epoch)
    v,s,raw=score(net,val)
    assert raw==raws[epoch-1] and v==trace[epoch-1]['validation']
summary=dict(seed=seed,epochs=150,updates=42600,selected_epoch=picked,best_val=best,last_val=trace[-1]['validation'],last_loss=trace[-1]['loss'],peak_mib=peak(),completed=time.time())
save(done(seed),summary)
log(finished=seed,**summary)
