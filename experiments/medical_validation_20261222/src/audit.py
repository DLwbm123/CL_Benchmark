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
ROOT=P.cwd().parent/'20261221_03'
def stages(r):
    key,seed,c=r['method'],r['seed'],r['config']
    assert len(r['epochs'])==6 and r['development']==(seed in (17,23))
    assert r['development'] or get('state/locked.json')['selected'][key]==c
    updates=0
    for k,best in enumerate(r['epochs']):
        root=ROOT if k==0 and seed!=23 else WD
        slot='%s_%02d_%s_%d'%(key,seed,c['id'] if k else 'start',k+1)
        expected=c['epochs'] if k else 50
        h=get(root/'private'/(slot+'.fit.json'))
        assert h['params']['seed']==seed and h['params']['method']==key and h['params']['site']==k+1
        batch=c.get('batch',4) if k else 4
        assert h['steps']==math.ceil([301,168,345,166,582,704][k]/batch)*expected
        rate=c['lr'] if k else .0002
        decay=c.get('decay',.99) if k else .99
        lam=c['lam'] if k else 0
        equal(h['params']['lr'],rate);equal(h['params']['weight'],lam)
        if k:updates+=h['steps']
        assert len(h['trace'])==expected
        assert best==h['best_epoch']==max(h['trace'],key=lambda i:i['selection'])['epoch']
        for i,v in enumerate(h['trace']):
            assert v['epoch']==i+1 and 0<=v['selection']<=100
            equal(v['lr'],rate*decay**i)
            if k and c.get('encoder_rate',1.)!=1.:equal(v['encoder_lr'],v['lr']*c['encoder_rate'])
            loss,seg,im,sk,tr=v['values']
            assert all(math.isfinite(t) for t in v['values'])
            assert abs(loss-seg-lam*(im+sk+tr))<1e-4
            if k:
                assert im>0 and sk>0
                if key=='cauaug':assert tr==0
                elif batch>1:assert tr>0
        assert (root/'weights'/(slot+'.pt')).stat().st_size>11000000
    assert updates==r['updates_after_first']
def development():
    original=get(ROOT/'state/locked.json')
    sig=None;rows=[];seeds={}
    allowed={}
    for f in P('spec').glob('*.json'):
        for x in get(f).get('runs',[]):
            allowed[x['key'],x['seed'],x['config']['id']]=x['config']
    for f in sorted(P('results').glob('*_??_?.json')):
        r=get(f)
        if not r.get('development'):continue
        key=r['method'];cfg=r['config'];seed=r['seed']
        assert seed in (17,23) and cfg==allowed[key,seed,cfg['id']]
        raw=get('private/'+f.stem+'.val.json')['slice']
        if sig is None:sig=denom(raw[0])
        assert denom(raw[0])==sig
        if not (key,seed) in seeds:
            if seed==17:
                tag='%s_17_%s'%(key,original['selected'][key]['id'])
                seeds[key,seed]=get(ROOT/'private'/(tag+'.val.json'))['slice'][0]
            else:seeds[key,seed]=raw[0]
        assert raw[0]==seeds[key,seed]
        verify_matrix(raw,[1,1,3,1,3,2],r['slice'])
        stages(r)
        rows.append(f.stem)
    return dict(valid_development=len(rows),validation_scores=66*len(rows),tags=rows)
def final():
    assert P('state/locked.json').exists() and P('state/evaluation.done').exists()
    locked=get('state/locked.json');total=0;sig=None
    for seed in range(1,6):
        refs=get(ROOT/('private/ref_%d.test.json'%seed))
        base=aggregate(refs,[3,8,4,8,5])
        for key,cfg in locked['selected'].items():
            tag='%s_%02d_%s'%(key,seed,cfg['id'])
            rec=get('results/'+tag+'.json')
            assert not rec['development'] and rec['seed']==seed and rec['config']==cfg
            stages(rec)
            r=get('results/%s_%d.test.json'%(key,seed))
            assert r['config']==cfg and r['seed']==seed and r['method']==key
            cases=get('private/%s_%d.test.json'%(key,seed))
            if sig is None:sig=denom(cases['initial'])
            assert sig==denom(cases['initial'])==denom(cases['stages'][0]) and sig[1:]==denom(refs)
            prior=get(ROOT/('private/%s_%d.test.json'%(key,seed)))
            assert prior['initial']==cases['initial'] and prior['stages'][0]==cases['stages'][0]
            z=verify_matrix(cases['stages'],[3,3,8,4,8,5],r)
            init=aggregate(cases['initial'],[3,3,8,4,8,5])
            equal(r['initial'],init);equal(r['reference'],base)
            equal(r['RMA'],st.mean(z[i][i]/base[i-1] for i in range(1,6)))
            equal(r['E_FWT'],st.mean(z[i][j]-init[j] for j in range(1,6) for i in range(j)))
            total+=1
    return dict(verified_test_runs=total,verified_test_scores=217*total)
if __name__=='__main__':
    out=development()
    if P('state/evaluation.done').is_file():out.update(final())
    print(json.dumps(out))
