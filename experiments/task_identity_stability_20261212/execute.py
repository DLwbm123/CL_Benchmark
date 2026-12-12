"""Sequential, case-level evaluation on held-out validation cases."""
import time,os,traceback,sys
from pathlib import Path as P
import numpy as np
from loader import (methods,torch,checkpoint_dir,build,features,scores,data,out)
from metrics import distances,evaluate,atomic,summary
STEP=os.environ['STEP']
target=out/STEP
val_counts=[5,2,4,20]
tr_counts=[25,7,17,45]
def current_train(t):
    # Never keep prior training images in the loader cache.
    batch=data.__wrapped__(t,'train')
    assert len(batch[2])==tr_counts[t]
    return batch

def compare_margin(S,counts):
    if len(counts)==1:return None
    ids=np.repeat(np.arange(len(counts)),counts)
    rest=S.copy()
    own=S[np.arange(len(S)),ids]
    rest[np.arange(len(S)),ids]=np.inf
    return [float(np.mean((rest.min(1)-own)[ids==k])) for k in range(len(counts))]

def drift(A,B):
    unit=lambda z:z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    return float(np.mean(1-np.sum(unit(A)*unit(B),axis=1)))

def validation(idx,seed):
    m=methods[idx]
    p=checkpoint_dir(m,seed)
    stats={s:([],0,0) for s in ('moving','fixed')}
    first=build(m,p,0)
    initial=[];fixed=[];rows=[]
    for t in range(4):
        net=build(m,p,t) if t else first
        batch=current_train(t)
        cur=features(net,m,batch)
        old=features(first,m,batch) if t else cur
        del batch
        held=[data(k,'val') for k in range(t+1)]
        outputs=[features(net,m,x) for x in held]
        initial.append(outputs[-1])
        fixed.append(features(first,m,held[-1]) if t else outputs[-1])
        fg=[scores(net,m,k,x)[0] for k,x in enumerate(held)]
        counts=list(map(len,fg))
        assert counts==val_counts[:t+1]
        dist={}
        for name,X,Z in [('moving',cur,outputs),('fixed',old,fixed)]:
            score,stats[name]=distances(X,Z,stats[name])
            for metric,S in score.items():
                dist[name+'_'+metric]=S
        if idx==3:
            for k in ('cosine','mahalanobis'):
                assert np.allclose(dist['moving_'+k],dist['fixed_'+k],rtol=1e-5,atol=1e-6)
        row=evaluate(t,dist,counts,fg)
        for k,S in dist.items():row[k]['margins']=compare_margin(S,counts)
        row.update(stage=t+1,cosine_drift=[drift(z0,zt) for z0,zt in zip(initial,outputs)])
        rows.append(row)
        print('stage',idx,seed,t+1,time.time(),flush=True)
        del net
    return dict(method=m,seed=seed,stages=rows,summary=summary(rows,['oracle',*dist]))

def main():
    gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
    assert gpu in (6,7)
    if STEP=='valid':
        job=validation
    elif STEP=='compact':
        from compact import validation_compact
        job=validation_compact
    elif STEP=='final':
        from locked import test_locked
        job=test_locked
    else:raise ValueError(STEP)
    # Share the slower encoder across lanes with the faster card handling 3/5.
    queue=[(idx,i) for i in range(1,6) for idx in (3,4,5,2,0,1) if (idx+i)%2==7-gpu]
    failures=[]
    for idx,i in queue:
        dest=target/f'r{idx}_{i}.json'
        if dest.exists():continue
        try:
            print('begin',idx,i,time.time(),flush=True)
            torch.manual_seed(i)
            result=job(idx,i)
            atomic(dest,result)
            print('done',idx,i,time.time(),torch.cuda.max_memory_allocated(),flush=True)
        except Exception:
            traceback.print_exc()
            failures.append((idx,i))
            torch.cuda.empty_cache()
            if len(failures)>=2:break
    print('failures',failures,flush=True)
    sys.exit(int(bool(failures)))
if __name__=='__main__':main()
