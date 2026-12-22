"""Recompute the six-site summaries from private integer counts without loading a model."""
import json, math, time, statistics as st
from pathlib import Path as P
from collections import Counter
WD=P.cwd()
def rd(path):return P(path).read_text()
def get(path):return json.loads(rd(path))
def equal(x,y):
    if x is None or y is None:assert x is y
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):equal(a,b)
    else:assert abs(float(x)-float(y))<1e-8,(x,y)
def aggregate(row,ns):
    assert list(map(len,row))==ns
    z=[]
    for cases in row:
        a=[]
        for t,p,g,m in cases:
            assert all(isinstance(q,int) for q in [t,p,g,m])
            assert 0<=t<=min(p,g) and 0<g<=m and p+g-t<=m and m%(256*256)==0
            a.append(200*t/(p+g))
        z.append(st.mean(a))
    return z

def denom(cases):
    return [[(g,m) for t,p,g,m in site] for site in cases]
def verify_matrix(cases,ns,row):
    assert len(cases)==6
    assert all(denom(t)==denom(cases[0]) for t in cases)
    z=[aggregate(t,ns) for t in cases];diag=[v[i] for i,v in enumerate(z)]
    equal(row['matrix'],z)
    equal(row['final'],st.mean(z[5]));equal(row['acquisition'],st.mean(diag))
    equal(row['old5'],st.mean(z[4][:5]));equal(row['old6'],st.mean(z[5][:5]))
    changes=[(z[5][j]-d)*100/d for j,d in enumerate(diag[:5]) if d>0]
    equal(row['BWTR'],st.mean(changes) if changes else None)
    return z
def check_fit(key,k,seed,epoch,config):
    name='start' if k==0 or key=='plain' else config['id']
    slot=('%s_%02d_%s_%d'%(key,seed,name,k+1)) if key!='plain' else 'ref_%02d_%d'%(seed,k+1)
    item=get('private/'+slot+'.fit.json')
    p=item['params'];single=key=='plain' or k==0
    assert p==dict(method=key,site=k+1,seed=seed,lr=.0002 if single else config['lr'],weight=0. if single else config['lam'])
    r=item['trace']
    assert len(r)==50 and item['steps']==50*math.ceil([301,168,345,166,582,704][k]/4)
    for j,v in enumerate(r):
        assert v['epoch']==j+1 and 0<=v['selection']<=100
        equal(v['lr'],p['lr']*.99**j)
        assert len(v['values'])==5 and all(math.isfinite(f) for f in v['values'])
        loss,seg,x,y,z=v['values']
        if single:assert x==y==z==0
        else:
            assert x>0 and y>0
            if key=='ted':assert z>0
            else:assert z==0
        assert abs(loss-seg-p['weight']*(x+y+z))<1.e-4
    best=max(r,key=lambda v:v['selection'])
    assert best['epoch']==item['best_epoch']==epoch
    equal(item['best_value'],best['selection'])
    assert P('weights/'+slot+'.pt').stat().st_size>11000000
    return item['steps']
def check_validation():
    ns=[1,1,3,1,3,2]
    rows=get('results/history.json');assert len(rows)==28
    sig=None;keys=set()
    archived=get('state/history.done').get('local_history_recomputed',True)
    for row in (rows if archived else []):
        i=(row['method'],row['schedule'],row['seed'],row['norm'])
        assert i not in keys;keys.add(i)
        tag='_old_' if row['schedule']=='adam' else '_std_'
        cases=get('private/'+row['method']+tag+str(row['seed'])+'.json')[row['norm']]
        verify_matrix(cases,ns,row)
        if sig is None:sig=denom(cases[0])
        assert sig==denom(cases[0])
    out=dict(history=len(keys)*6*sum(ns))
    count=0
    for f in P('results').glob('*.json'):
        if not (f.stem.startswith(('cauaug_','ted_')) and '.test' not in f.stem):continue
        r=get(f)
        if not r['development']:continue
        assert r['seed'] in [17,23]
        trials=get('private/'+f.stem+'.val.json')
        for mode in ('slice','frozen'):
            verify_matrix(trials[mode],ns,r[mode])
            if sig is None:sig=denom(trials[mode][0])
            assert denom(trials[mode][0])==sig
        assert sum(check_fit(r['method'],k,r['seed'],ep,r['config']) for k,ep in enumerate(r['epochs']))==r['updates']==28450
        count+=1
    out.update(development_runs=count,dev_case_scores=count*2*6*sum(ns))
    return out
def check_test():
    assert P('state/evaluation.done').is_file() and P('state/formal.done').is_file()
    locked=get('state/locked.json')
    assert locked['finalized'] and set(locked['selected'])=={'ted','cauaug'}
    rows=0;ns=[3,3,8,4,8,5];sig=None
    assert locked['seeds']==[1,2,3,4,5]
    for seed in locked['seeds']:
        plain=get('private/ref_%d.test.json'%seed)
        refs=aggregate(plain,ns[1:])
        equal(refs,get('results/ref_%d.test.json'%seed)['reference'])
        ep=get('results/anchor_%d.json'%seed)['epochs']
        assert len(ep)==5
        for k,v in enumerate(ep,1):check_fit('plain',k,seed,v,None)
        for key,config in locked['selected'].items():
            row=get('results/%s_%d.test.json'%(key,seed))
            assert row['config']==config and row['method']==key and row['seed']==seed
            run=get('results/%s_%02d_%s.json'%(key,seed,config['id']))
            assert not run['development'] and run['config']==config
            assert sum(check_fit(key,k,seed,ep,config) for k,ep in enumerate(run['epochs']))==run['updates']==28450
            results=get('private/%s_%d.test.json'%(key,seed))
            if sig is None:sig=denom(results['initial'])
            assert sig==denom(results['initial'])==denom(results['stages'][0]) and sig[1:]==denom(plain)
            z=verify_matrix(results['stages'],ns,row)
            init=aggregate(results['initial'],ns)
            equal(row['initial'],init);equal(row['reference'],refs)
            equal(row['RMA'],st.mean(z[i][i]/refs[i-1] for i in range(1,6)))
            equal(row['E_FWT'],st.mean(z[i][j]-init[j] for j in range(1,6) for i in range(j)))
            rows+=1
    return dict(trained=rows,reference_runs=25,test_scores=rows*7*sum(ns),reference_scores=5*sum(ns[1:]),patients=sum(ns))
if __name__=='__main__':
    validation=check_validation()
    if P('state/evaluation.done').exists():validation.update(check_test())
    print(json.dumps(validation))
