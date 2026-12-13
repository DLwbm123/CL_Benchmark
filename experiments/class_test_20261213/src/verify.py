"""Run on the controlled volume. Outputs contain no case-level values."""
from pathlib import Path as P
import numpy as np
import os,json,statistics as st,sys,itertools
from mapping import PAPER,SHORT,NATIVE,EXTRAS
def load(p):return json.loads(p.read_text())
def save(p,data):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
    t.replace(p)
def close(x,y):
    if not np.allclose(x,y,rtol=0,atol=2e-9):raise ValueError('summary mismatch')
def check_den(z):
    assert z.ndim==3 and z.shape[0]==9 and z.shape[2]==3
    assert np.all(z>=0) and np.all(z[:,:,0]<=z[:,:,1:].min(2))
    assert np.all(z[:,:,1].sum(1)==z[:,:,2].sum(1))
    assert (z[:,1:,2]>0).all()
def expected_names():
    paths=[f'{g}_{s}' for g,_,s,_ in load(P('state/plan.json'))]
    paths.extend(f'extra_{g}_{i}' for g in EXTRAS for i in range(1,6))
    paths.extend(f'native_{g}_{i}' for g in NATIVE for i in range(1,6))
    return set(paths)
def check_row(a,b,stats,truth):
    assert a['group']==b['group'] and a['seed']==b['seed'] and a['split']==b['split']=='test'
    def check_labels(k,z):
        if k not in truth:truth[k]=z
        else:assert np.array_equal(truth[k],z)
    if a['group'].startswith('native_'):
        for t,counts in enumerate(a['cases']):
            v=np.asarray(counts)
            assert v.shape==(9,8,8) and np.all(v.sum((1,2))==150*65536)
            seen=[4,6,8][t]
            check_labels(('native',t),v.sum(2))
            if t==2:check_labels(3,v.sum(2))
            dice=2*np.diagonal(v,axis1=1,axis2=2)[:,1:seen]/(v.sum(1)+v.sum(2))[:,1:seen]
            close(dice.mean(0),b['values'][t])
            stats['native']+=1
        return None
    assert len(a['stages'])==len(b['d'])==3
    assert a['errors']==b['errors']
    last=[]
    for t,row in enumerate(a['stages']):
        if row is None:
            assert str(t) in a['errors'] and b['d'][t] is None
            continue
        assert len(row)==t+1==len(b['d'][t])
        for j,r in enumerate(row):
            v=np.asarray(r['cases'],dtype=np.float64)
            check_den(v)
            assert v.shape==(9,(4,3,3)[j],3) and (v[:,:,1].sum(1)==65536*100).all()
            check_labels(j,v[:,:,2])
            per_case=100*((2*v[:,:,0]+1e-5)/(v[:,:,1]+v[:,:,2]+1e-5)).mean(1)
            close(per_case.mean(),b['d'][t][j])
            if t==2:last.append(per_case)
            stats['cells']+=1
        stats['stages']+=1
    if a['whole'] is not None:
        for key in ['main','matched']:
            z=a['whole'] if key=='main' else a['whole'].get(key)
            if z is None:continue
            v=np.asarray(z['cases'],dtype=np.float64)
            check_den(v)
            assert (v[:,:,1].sum(1)==65536*150).all() and v.shape==(9,8,3) and z['slices']==1350
            check_labels(3,v[:,:,2])
            close(100*sum(z['slice_sum'])/(8*1350),z['wcd'])
            close(np.mean(2*v[:,1:,0]/(v[:,1:,1]+v[:,1:,2]))*100,z['fg'])
            close(z['wcd'],b['wcd' if key=='main' else 'matched_wcd'])
            stats['whole' if key=='main' else 'controller_check']+=1
    else:assert '2' in a['errors'] and 'wcd' not in b
    return np.mean(last,0) if last else None
def stats_one(arr,methods,compare):
    # All methods share a resampled seed and patient vector for each draw.
    m=arr.mean((1,2))
    rank=np.argsort(-m)
    lead,second=rank[:2]
    delta=arr[lead]-arr[second]
    leave_seed=(delta.sum()-delta.sum(1))/36
    leave_case=(delta.sum()-delta.sum(0))/40
    n=20000
    rng=np.random.default_rng(20261213)
    sx=rng.multinomial(5,[.2]*5,size=n)/5
    cx=rng.multinomial(9,[1/9]*9,size=n)/9
    crossed=(sx[:,:,None]*cx[:,None,:]).reshape(n,45)@arr.reshape(len(methods),45).T
    exact=np.array(list(itertools.product(range(5),repeat=5)),int)
    seedonly=arr.mean(2)[:,exact].mean(2).T
    r=dict(methods=methods,top=[methods[lead],methods[second]],gap=float(m[lead]-m[second]),seed_wins=int(np.sum(delta.mean(1)>0)),
           seed_losses=int(np.sum(delta.mean(1)<0)),paired=delta.mean(1).tolist(),
           leave_one_seed_gap=leave_seed.tolist(),leave_one_case_range=[float(leave_case.min()),float(leave_case.max())],
           leave_case_wins=int((leave_case>0).sum()),n=n,seed=20261213)
    for k,x in [('seed_exact',seedonly),('crossed',crossed)]:
        top=x.max(1,keepdims=True)
        winners=np.abs(x-top)<1e-10
        rr=(winners/winners.sum(1,keepdims=True)).mean(0)
        r[k]=dict(top_share={g:float(v) for g,v in zip(methods,rr)},reps=len(x),
                  gap_interval=np.percentile(x[:,lead]-x[:,second],[2.5,97.5]).tolist())
        assert abs(rr.sum()-1)<1e-9
    return r
def verify(final=True):
    counts=dict(cells=0,whole=0,controller_check=0,native=0,stages=0)
    truth={};bad={};matrix={};traces=[];plans=expected_names()
    present={q.stem for q in P('summary').glob('*.json')}
    assert present<=plans
    if final:assert present==plans
    for name in sorted(present):
        r=load(P('summary')/(name+'.json'))
        assert r['group'] in SHORT
        a=load(P('private')/(name+'.json'))
        z=check_row(a,r,counts,truth)
        if z is not None:matrix[r['group'],r['seed']]=z
        if r.get('errors'):bad[name]=r['errors']
        if r['group'] in PAPER and r['seed']:
            if r.get('config',{}).get('seed')!=str(r['seed']):traces.append(name)
    details=dict(records=len(present),planned=len(plans),scores=counts,exceptions=bad,seed_header_flags=traces,
                 test_cases=9,local_slices=900,whole_slices=1350,same_ground_truth_counts=True)
    print(details,flush=True)
    if final:
        pool=[g for g in PAPER if all((g,i) in matrix for i in range(1,6))]
        arr=np.stack([[matrix[g,i] for i in range(1,6)] for g in pool])
        assert arr.shape==(len(pool),5,9)
        details['ranking']=stats_one(arr,pool,None)
        save(P('state/verified.json'),details)
if __name__=='__main__':verify()
