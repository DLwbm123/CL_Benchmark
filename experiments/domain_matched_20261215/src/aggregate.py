"""Aggregate on the protected machine. Input counts and subject-level scores stay private."""
from pathlib import Path
from statistics import mean
import math,os
import numpy as np
from record import (ROOT,STATE,NAMES,SEEDS,TRAIN,VALID,TEST,CASES,STEPS,ARMS,
                    read,write,statefile,verify,saved)
SEQ=Path(os.environ['SEQUENCE_PATH'])
ALL=(*ARMS,'D3','D4')
DRAWS=20000
CONTRASTS={'R1-R0':{'R1':1,'R0':-1},'D4-D3':{'D4':1,'D3':-1},
           'D3-R0':{'D3':1,'R0':-1},'D4-R1':{'D4':1,'R1':-1},
           'gain_difference':{'D4':1,'D3':-1,'R1':-1,'R0':1}}

def metrics(m):
    assert len(m)==7 and all(len(row)==6 for row in m)
    learned=[m[j+1][j] for j in range(6)]
    old=learned[:5]
    bwt=[m[6][j]-learned[j] for j in range(5)]
    bwtr=100*mean(q/d for q,d in zip(bwt,old)) if min(old)>0 else None
    future=[m[t][j] for t in range(1,6) for j in range(t,6)]
    ef=[m[t][j]-m[0][j] for t in range(1,6) for j in range(t,6)]
    assert len(future)==15 and len(ef)==15
    return {'A-Dice':mean(m[-1]),'BWT':mean(bwt),'BWTR':bwtr,
            'old_initial':mean(old),'old_final':mean(m[-1][:5]),'initial':mean(learned),
            'future':mean(future),'E-FWT':mean(ef)}

def current(r,i,arm,ground):
    assert r['seed']==i and r['complete'] and r['results']['R0'][:2]==r['results']['R1'][:2]
    matrix=[];values=[]
    for t,row in enumerate(r['results'][arm]):
        assert len(row)==6
        av=[]
        for j,counts in enumerate(row):
            assert len(counts)==CASES[j] and sum(c[3] for c in counts)==TEST[j]*256**2
            vals=[]
            for k,(tp,pos,gt,size) in enumerate(counts):
                assert 0<=tp<=min(pos,gt) and gt>0 and pos+gt-tp<=size
                assert ground.setdefault((j,k),(gt,size))==(gt,size)
                vals.append(200*tp/(pos+gt))
            av.append(mean(vals))
            if t==6:values.append(np.asarray(vals))
        matrix.append(av)
    return dict(seed=i,matrix=matrix,metrics=metrics(matrix)),values

def archived(i,arm):
    p=SEQ/('main' if i<4 else 'added')/f's{i}_{arm}'
    data=read(p/'test.private.json')
    info=read(p/'summary.json')['stages']
    assert [r['stage'] for r in info]==list(range(1 if arm=='D3' else 2,7))
    for r in info:
        j=r['stage']-1
        assert (r['name'],r['train_slices'],r['val_slices'],r['steps'])==(NAMES[j],TRAIN[j],VALID[j],STEPS[j])
        assert r['replay_draws']==(0 if arm=='D3' else r['steps']*8)
        assert 1<=r['selected_epoch']<=50
    m=[];values=[]
    for t,key in enumerate(['initial','1','2','3','4','5','6']):
        row=[]
        for j,item in enumerate(data[key]):
            y=[100*r[0] for r in item['blocks']]
            assert len(y)==CASES[j] and all(0<=q<=100 for q in y)
            assert abs(mean(y)-100*item['score'])<1.e-6
            row.append(mean(y))
            if t==6:values.append(np.asarray(y))
        m.append(row)
    return dict(seed=i,matrix=m,metrics=metrics(m)),values

def uncertainty(raw,arms):
    rng=np.random.default_rng(20261215)
    sw=rng.multinomial(5,[.2]*5,DRAWS)/5
    pw=[rng.multinomial(n,[1/n]*n,DRAWS)/n for n in CASES]
    z={};v={};res={}
    for key in ALL:
        z[key]=np.zeros((DRAWS,5))
        v[key]=np.array([r['metrics']['A-Dice'] for r in arms[key]])
        for j in range(6):
            a=np.stack([r[j] for r in raw[key]])
            assert a.shape==(5,CASES[j])
            z[key]+=pw[j]@a.T/6
    for key,weights in {**{k:{k:1} for k in ALL},**CONTRASTS}.items():
        draws=sum(s*z[k] for k,s in weights.items())
        vals=sum(s*v[k] for k,s in weights.items())
        dist=(draws*sw).sum(1)
        res[key]=dict(per_seed=vals.tolist(),interval=np.percentile(dist,[2.5,97.5]).tolist())
    return res

def main():
    workers=read(STATE/'workers.json')
    assert workers['done']=={str(i):0 for i in SEEDS} and not workers['running']
    training=[];raw={k:[] for k in ALL};arms={k:[] for k in ALL}
    ground={}
    for i in SEEDS:
        res=read(ROOT/'private'/f'r{i}.json')
        for arm in ALL:
            if arm in ARMS:
                last_bn=0
                for t in range(1,7):
                    r=read(statefile(i,arm,t))
                    verify(r,i,arm,t)
                    assert r['start_bn']==last_bn
                    last_bn=r['selected_bn']
                    assert saved(i,arm,t).stat().st_size>11000000
                    if t>1 or arm=='R0':
                        training.append({k:v for k,v in r.items() if k!='history'})
                entry,y=current(res,i,arm,ground)
            else:
                entry,y=archived(i,arm)
            arms[arm].append(entry);raw[arm].append(y)
    assert len(training)==55 and sum(r['steps']for r in training)==131500
    assert sum(r['replay']for r in training)==482000
    assert len(ground)==sum(CASES)
    anchors={b:max(abs(v-w) for u,q in zip(arms[a],arms[b]) for t in [0,1]
                   for v,w in zip(u['matrix'][t],q['matrix'][t])) for a,b in [('R0','R1'),('D3','D4')]}
    assert anchors['R1']==0 and anchors['D4']<.01
    output=dict(complete=True,arms=arms,domains=NAMES,test_counts=CASES,training=training,
                anchor_max_gap=anchors,verified_test_volumes=len(ground),resamples=DRAWS,
                uncertainty=uncertainty(raw,arms))
    write(ROOT/'summary'/'totals.json',output)
    print('complete',len(training),len(ground),anchors)
if __name__=='__main__':main()
