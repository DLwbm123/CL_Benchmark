"""Small files shared by the independent runs. No patient-level data in public reports."""
from pathlib import Path
import os,json,time,math
ROOT=Path.cwd()
STATE=ROOT/'state'
SEEDS=tuple(range(1,6))
NAMES=('ISBI','ISBI_1.5','I2CVB','UCL','BIDMC','HK')
TRAIN=(345,582,704,166,301,168)
VALID=(75,130,192,52,94,48)
TEST=(158,254,320,100,126,72)
CASES=(8,8,5,4,3,3)
CONFIG=dict(method='D3',rank=8,alpha=16,epochs=50,encoder_lr=1.e-4,head_lr=3.e-4,
            batch=8,eval_batch=8,weight_decay=.01)
ACTIVE=91081264
BRANCH=4220640
def read(q):
    return json.loads(q.read_text())
def write(q,item):
    assert ROOT in q.resolve().parents
    tmp=q.with_suffix('.writing')
    tmp.write_text(json.dumps(item,allow_nan=False)+'\n')
    tmp.replace(q)
def statefile(i,t):
    return STATE/f's{i}_{t}.json'
def saved(i,t):
    return ROOT/'weights'/f'r{i}'/f's{t:02d}.pt'
def emit(i,event,**kw):
    item=dict(event=event,seed=i,time=time.time(),**kw)
    print(json.dumps(item,allow_nan=False),flush=True)
    write(STATE/f'progress_{i}.json',item)
def verify(r,i,t):
    j=t-1
    assert (r['seed'],r['stage'],r['name'])==(i,t,NAMES[j])
    assert r['steps']==50*math.ceil(TRAIN[j]/8)
    assert r['train_slices']==TRAIN[j] and r['val_slices']==VALID[j]
    assert r['total_params']==ACTIVE+(t-1)*BRANCH and r['trainable_params']==BRANCH
    assert r['active_params']==ACTIVE and r['adapter_params']==294912
    assert len(r['history'])==50 and [h[0] for h in r['history']]==list(range(1,51))
    scores=[h[2] for h in r['history']]
    assert scores.index(max(scores))+1==r['selected_epoch'] and max(scores)==r['val']
    assert 0<=r['val']<=1 and abs(r['val']-r['validated'])<=1.e-5
    assert all(math.isfinite(z) for row in r['history'] for z in row)
