"""Two lanes. The current-stage training cases update sufficient statistics once."""
from base import *
import time,traceback
def distances(train,tests,stats):
    centers,scatter,df=stats
    center=train.mean(0)
    centers.append(center)
    delta=train-center
    scatter+=delta.T@delta
    df+=len(train)-1
    cov=scatter/df
    shrunk=.9*cov+max(.1*cov.trace()/len(cov),1e-12)*np.eye(len(cov))
    M=np.stack(centers)
    X=np.concatenate(tests)
    def unit(v):
        return v/np.linalg.norm(v,axis=1,keepdims=True).clip(min=1e-12)
    cosine=1-unit(X)@unit(M).T
    diff=(X[:,None]-M[None]).reshape(-1,M.shape[1])
    whiten=np.linalg.solve(np.linalg.cholesky(shrunk),diff.T)
    mahal=np.sqrt(np.sum(whiten**2,axis=0)).reshape(len(X),len(M))
    assert np.isfinite(cosine).all() and np.isfinite(mahal).all()
    return {'cosine':cosine,'mahalanobis':mahal},(centers,scatter,df)

def detect(idscore,unknown):
    # Higher score means OOD. Evaluate the whole empirical ROC including ties.
    z=unknown[:,None]-idscore[None]
    threshold=np.sort(unknown)[len(unknown)-int(np.ceil(.95*len(unknown)))]
    return dict(auroc=float(np.mean((z>0)+.5*(z==0))),fpr95=float(np.mean(idscore>=threshold)),
                n_id=len(idscore),n_ood=len(unknown))

def evaluate(t,dist,counts,oracle):
    result={}
    n=sum(counts[:t+1])
    truth=np.repeat(np.arange(t+1),counts[:t+1])
    for key,score in {'oracle':None,**dist}.items():
        pred=truth if score is None else score[:n].argmin(1)
        hit=truth==pred
        cm=np.zeros((t+1,t+1),dtype=int)
        np.add.at(cm,(truth,pred),1)
        per_task=[float(hit[truth==k].mean()) for k in range(t+1)]
        dice=[float((v*hit[truth==k]).mean()) for k,v in enumerate(oracle)]
        row=dict(confusion=cm.tolist(),accuracy=float(hit.mean()),recall=per_task,
                 macro=float(np.mean(per_task)),dice=dice,a_dice=float(np.mean(dice)))
        if score is not None and t<3:
            nearest=score.min(axis=1)
            row['ood']=detect(nearest[:n],nearest[n:])
            row['future']=[detect(nearest[:n],q) for q in np.split(nearest[n:],np.cumsum(counts[t+1:])[:-1])]
        result[key]=row
    return result

def atomic(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2))
    tmp.replace(path)

def run(idx,i):
    m=methods[idx]
    dest=out/f'r{idx}_{i}.json'
    if dest.exists():return
    p,ref=locations(m,i)
    print('begin',idx,i,time.time(),flush=True)
    stats=([],0,0)
    rows=[]
    for t in range(4):
        net=build(m,p,t)
        train=features(net,m,data(t,'train'))
        tests=[features(net,m,data(j,'test')) for j in range(4)]
        dist,stats=distances(train,tests,stats)
        oracle=[];errors=[];archived=[]
        for k in range(t+1):
            fg,err,old=verify(net,m,k,ref[t][k])
            oracle.append(fg)
            errors.append(err)
            archived.append(old)
        counts=list(map(len,tests))
        assert counts==[10,4,7,30] and len(train)==[25,7,17,45][t]
        row=evaluate(t,dist,counts,oracle)
        row.update(stage=t+1,n_train=len(train),reference=ref[t][:t+1],rescored=archived,
                   max_error=max(errors),stat_bytes=int(stats[1].nbytes+sum(z.nbytes for z in stats[0])+8))
        rows.append(row)
        print('stage',idx,i,t+1,'archive_error',max(errors),'time',time.time(),flush=True)
        del net
    result=dict(method=m,seed=i,stages=rows,summary={})
    for key in ('oracle','cosine','mahalanobis'):
        scores=[r[key] for r in rows]
        diag=np.array([r['dice'][k] for k,r in enumerate(scores[:3])])
        diff=np.array(scores[-1]['dice'][:3])-diag
        item=dict(a_dice=scores[-1]['a_dice'],bwt=float(diff.mean()),
                  bwtr=float((diff/diag).mean()) if np.all(diag>0) else None,
                  delta=scores[-1]['a_dice']-rows[-1]['oracle']['a_dice'],
                  accuracy=scores[-1]['accuracy'],macro=scores[-1]['macro'],
                  routing_change=float(np.mean([scores[-1]['recall'][k]-scores[k]['recall'][k] for k in range(3)])))
        if key!='oracle':
            for metric in ('auroc','fpr95'):
                item[metric]=float(np.mean([r['ood'][metric] for r in scores[:3]]))
        result['summary'][key]=item
    atomic(dest,result)
    print('done',idx,i,time.time(),flush=True)

gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
# Balance the slower image encoder across both lanes.
jobs=[(idx,i) for i in range(1,6) for idx in [0,1,2,3,4,5] if (idx+i)%2==gpu-6]
failed=[]
for idx,i in jobs:
    try:
        run(idx,i)
    except Exception:
        traceback.print_exc()
        failed.append((idx,i))
        torch.cuda.empty_cache()
print('failures',failed,flush=True)
sys.exit(int(bool(failed)))
