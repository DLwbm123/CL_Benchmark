"""Frozen task definitions. One independently initialized reference for every post-first task and seed."""
from pathlib import Path as P
import time, json, os
FOLLOWUP=os.environ.get('SERIES','0')=='1'
INDICES=[50,51,52,53,54,65,66,67,68,69] if FOLLOWUP else list(range(80))
COUNT=len(INDICES)
MAX_RATE=.0003 if FOLLOWUP else .001
def recipe(k):return 'C' if FOLLOWUP else ('A' if k<40 else 'B')

# patients: train, validation, test; slices: train, validation, test
tasks=[
    ('domain',2,[7,2,3],[168,48,72]), ('domain',3,[18,4,8],[345,75,158]),
    ('domain',4,[7,2,4],[166,52,100]), ('domain',5,[18,4,8],[582,130,254]),
    ('domain',6,[11,3,5],[704,192,320]), ('organ',2,[7,2,4],[166,52,100]),
    ('organ',3,[17,4,7],[1421,343,496]), ('organ',4,[45,20,30],[1963,894,1223])]
def job(idx):
    n,seed0=divmod(idx%40,5)
    return (*tasks[n],seed0+1)
def file(k):return P('weights')/('w%02d.pt'%k)
def result(k):return P('state')/('j%02d.json'%k)
def done(k):return P('state')/('d%02d.json'%k)
def read(p):return json.loads(P(p).read_text())
def dump(p,obj):
    p=P(p)
    q=p.with_suffix('.part')
    q.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')
    q.replace(p)
def steps(idx):return (job(idx)[3][0]+7)//8*150
def valid(k):
    t=done(k)
    if not t.exists():return False
    a=read(t)
    s,j,_,_,seed=job(k)
    group=recipe(k)
    assert a['recipe']==group and 1<=a['best_epoch']<=150 and a['best_val']>=a['last_val']
    assert file(k).exists() and a['seed']==seed and a['epoch']==150 and a['updates']==steps(k)
    assert a['scenario']==s and a['task']==j and a['index']==k
    return True
