"""Compute subject-level scores on the controlled volume and export aggregates only."""
import json,math
from pathlib import Path as P
from statistics import mean
import numpy as np

METRICS=('A-Dice','old5','new2','foreground')
TITLES=('T1','T2','T3','MYO','LA','LV','RA','RV','AO','PA')
KEYS=('full','pnn','mib','er_ml','protect_O')
def close(a,b,tol=1e-7):
    assert np.allclose(a,b,atol=tol,rtol=0),(np.shape(a),np.shape(b))
def verify_counts(item,task,truth):
    classes=(4,3,3,8)[task]
    v=np.asarray(item['cases'])
    assert v.shape==(9,classes,3)
    assert (v>=0).all() and (v[:,:,0]<=v[:,:,1:].min(2)).all() and (v[:,:,2]>0).all()
    assert (v[:,:,1:].sum(1)==(150 if task==3 else 100)*256*256).all()
    if task in truth:assert np.array_equal(v[:,:,2],truth[task])
    else:truth[task]=v[:,:,2].copy()
    denom=v[:,:,1]+v[:,:,2]
    if task<3:
        d=100*((2*v[:,:,0]+1.e-5)/(denom+1.e-5)).mean(1)
        close(d.mean(),item['dice'])
        return d
    assert item['slices']==1350 and len(item['slice_sum'])==8
    assert all(0<=a<=1350 for a in item['slice_sum'])
    close(100*mean(item['slice_sum'])/1350,item['wcd'])
    fg=200*v[:,1:,0]/denom[:,1:]
    close(fg.mean(),item['fg'])
    return fg

def one(key,seed,rec,truth):
    assert rec['split']=='test' and rec['group']==key and rec['seed']==seed
    assert not rec.get('errors')
    if key=='full':
        local=rec['local']
    else:local=rec['stages'][-1]
    assert len(local)==3
    parts=np.stack([verify_counts(obj,t,truth) for t,obj in enumerate(local)],1)
    whole=verify_counts(rec['whole'],3,truth)
    scores=np.stack([parts.mean(1),whole[:,:5].mean(1),whole[:,5:].mean(1),whole.mean(1)],1)
    detail=dict(seed=seed,local=parts.mean(0).tolist(),structures=whole.mean(0).tolist(),
                WCD=rec['whole']['wcd'],**{k:float(w) for k,w in zip(METRICS,scores.mean(0))})
    assert all(0<=detail[m]<=100 for m in (*METRICS,'WCD'))
    close(detail['A-Dice'],mean(detail['local']))
    close(detail['foreground'],mean(detail['structures']))
    return detail,scores

def draws():
    rng=np.random.default_rng(20261214)
    seeds=rng.multinomial(5,[.2]*5,size=20000)/5
    patients=rng.multinomial(9,[1/9]*9,size=20000)/9
    return (seeds[:,:,None]*patients[:,None,:]).reshape(-1,45)

def sensitivity(data,w,difference):
    assert data.shape==(5,9,len(METRICS)) and np.isfinite(data).all()
    dist=w@data.reshape(45,len(METRICS))
    out={}
    for j,m in enumerate(METRICS):
        a=data[:,:,j];perseed=a.mean(1)
        drop_seed=(a.sum()-a.sum(1))/36
        drop_subject=(a.sum()-a.sum(0))/40
        out[m]=dict(mean=float(a.mean()),sd=float(perseed.std(ddof=1)),
                 interval=np.percentile(dist[:,j],[2.5,97.5]).tolist(),
                 omit_seed=[float(drop_seed.min()),float(drop_seed.max())],
                 omit_case=[float(drop_subject.min()),float(drop_subject.max())])
        if difference:
            out[m].update(positive=int((perseed>0).sum()),zero=int((perseed==0).sum()),
                          negative=int((perseed<0).sum()),delta_by_seed=perseed.tolist())
    return out
def load(p):return json.loads(P(p).read_text())
def collect(folder,archive=None):
    groups={};cells={};truth={}
    for key in KEYS if archive is not None else ('full',):
        rows=[];sample=[]
        for i in range(1,6):
            p=folder/'private'/f'counts_{i}.json' if key=='full' else archive/'private'/f'{key}_{i}.json'
            rec=load(p)
            detail,values=one(key,i,rec,truth)
            rows.append(detail);sample.append(values)
        groups[key]=rows;cells[key]=np.stack(sample)
    w=draws()
    intervals=sensitivity(cells['full'],w,False)
    contrasts={k:sensitivity(cells['full']-a,w,True) for k,a in cells.items() if k!='full'}
    return dict(scores=groups,uncertainty=intervals,paired=contrasts,
        design=dict(seed_ids=[1,2,3,4,5],subjects=9,local_volumes_per_task=9,
        slices=[900,900,900,1350],resamples=20000,resample_seed=20261214,
        checked_local_cells=15*len(groups),checked_whole_outputs=5*len(groups),
        same_target_counts_by_subject=True))
