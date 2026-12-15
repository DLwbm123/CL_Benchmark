"""Frozen six-domain design and local receipts."""
from pathlib import Path
import os,json,time,math
ROOT=Path.cwd()
STATE=ROOT/'state'
SEEDS=tuple(range(1,6))
NAMES=('ISBI','ISBI_1.5','I2CVB','UCL','BIDMC','HK')
ORDER=(3,5,6,4,1,2)
TRAIN=(345,582,704,166,301,168)
VALID=(75,130,192,52,94,48)
TEST=(158,254,320,100,126,72)
CASES=(8,8,5,4,3,3)
STEPS=tuple(50*math.ceil(n/8) for n in TRAIN)
ARMS=('R0','R1')
def read(p):return json.loads(p.read_text())
def write(q,item):
    assert ROOT in q.resolve().parents
    tmp=q.with_suffix('.writing')
    tmp.write_text(json.dumps(item,allow_nan=False)+'\n')
    tmp.replace(q)
def tag(arm,t):
    assert arm in ARMS and t in range(7)
    return 'S' if t<2 else arm
def statefile(i,arm,t):return STATE/f's{i}_{tag(arm,t)}_{t}.json'
def saved(i,arm,t):return ROOT/'weights'/f'r{i}'/f'{tag(arm,t)}_{t}.pt'
def emit(i,event,**kw):
    item=dict(event=event,seed=i,time=time.time(),**kw)
    print(json.dumps(item,allow_nan=False),flush=True)
    write(STATE/f'progress_{i}.json',item)
def verify(r,i,arm,t):
    j=t-1
    assert (r['seed'],r['stage'],r['name'],r['arm'])==(i,t,NAMES[j],tag(arm,t))
    assert r['steps']==STEPS[j] and r['current']==50*TRAIN[j]
    assert r['train_slices']==TRAIN[j] and r['val_slices']==VALID[j] and r['params']==2915808
    assert r['replay']==(8*STEPS[j] if arm=='R1' and t>1 else 0)
    assert len(r['history'])==50 and [h[0] for h in r['history']]==list(range(1,51))
    hist=[h[2] for h in r['history']]
    assert hist.index(max(hist))+1==r['selected_epoch'] and max(hist)==r['val']
    assert 0<=r['val']<=1 and abs(r['val']-r['validated'])<=1.e-6
    assert r['selected_bn']==r['start_bn']+math.ceil(TRAIN[j]/8)*r['selected_epoch']
    assert all(math.isfinite(z) for row in r['history'] for z in row)
