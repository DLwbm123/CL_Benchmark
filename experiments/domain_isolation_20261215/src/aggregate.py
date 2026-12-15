"""Run after all five workers close. Export aggregate scores only from restricted counters."""
from pathlib import Path
from statistics import mean
import json,os,math
import numpy as np
from record import ROOT,STATE,SEEDS,NAMES,TEST,CASES,read,write,statefile,verify,saved
SEQ=Path(os.environ['SEQUENCE_PATH'])
PREV=Path(os.environ['PRIOR_PATH'])
ARMS=('D3','D4','D5','D6','B')
RESAMPLES=20000

def metrics(m):
    diag=[row[j] for j,row in enumerate(m)]
    final=m[5]
    assert all(0<v<=100 for v in diag)
    return {'A-Dice':mean(final),'initial':mean(diag),
            'old_initial':mean(diag[:5]),'old_final':mean(final[:5]),
            'BWT':mean(final[j]-diag[j] for j in range(5)),
            'BWTR':100*mean(final[j]/diag[j]-1 for j in range(5))}

def old(arm,i):
    if arm=='D6':
        rec=read(PREV/'private'/f'd{i}.json')
    else:
        group='extensions' if arm=='D5' else ('main' if i<4 else 'added')
        rec=read(SEQ/group/f's{i}_{arm}'/'test.private.json')
    out=[]; scores=[]
    for t in range(1,7):
        row=[]
        for j,item in enumerate(rec[str(t)][:t]):
            y=[r[0] for r in item['blocks']]
            assert len(y)==CASES[j] and all(0<=q<=1 for q in y)
            assert abs(mean(y)-item['score'])<1.e-7
            row.append(100*mean(y))
            if t==6:scores.append(np.array(y)*100)
        assert len(row)==t
        out.append(row)
    return dict(seed=i,matrix=out,metrics=metrics(out)),scores

def reference_log(i):
    group='main' if i<4 else 'added'
    path=SEQ/group/f's{i}_D3'/'run.log'
    return [json.loads(s) for s in path.read_text().splitlines()
            if s.startswith('{"event": "first_step"') or s.startswith('{"event": "epoch"')][:2]

def reported(i):
    p=read(ROOT/'private'/f'r{i}.json')
    assert p['complete'] and p['seed']==i and len(p['records'])==6
    m=[]; final=[]; audits=[]
    for t,row in enumerate(p['records'],1):
        assert len(row)==t
        scores=[]
        for j,z in enumerate(row):
            assert z['stage']==t and z['route']==j+1
            vals=z['values']
            assert len(vals)==CASES[j] and all(0<=u<=1 for u in vals)
            assert abs(mean(vals)-z['score'])<1.e-7
            assert z['pixels']==TEST[j]*256*256 and 0<=z['changed_pixels']<=z['pixels']
            scores.append(100*mean(vals))
            if t==6:final.append(100*np.asarray(vals))
            diag=p['records'][j][j]['values']
            gap=max(abs(v-u) for v,u in zip(vals,diag))
            assert gap==z['max_case_gap']
            if t>j+1:
                audits.append(dict(seed=i,stage=t,domain=j+1,pixels=z['pixels'],
                    changed_pixels=z['changed_pixels'],volumes=len(vals),max_gap_pp=100*gap))
        m.append(scores)
    assert len(audits)==15
    return dict(seed=i,matrix=m,metrics=metrics(m)),final,audits

def bootstrap(allvals,table):
    rng=np.random.default_rng(20261215)
    sw=rng.multinomial(5,[.2]*5,RESAMPLES)/5
    result={}
    draws=[rng.multinomial(n,[1./n]*n,RESAMPLES)/n for n in CASES]
    for arm in ARMS:
        z=np.zeros((RESAMPLES,5))
        for j in range(6):
            xs=np.stack([r[j] for r in allvals['B']])
            assert xs.shape==(5,CASES[j])
            if arm!='B':xs=xs-np.stack([r[j] for r in allvals[arm]])
            z+=draws[j]@xs.T/6
        values=[r['metrics']['A-Dice'] for r in table['B']]
        if arm!='B':
            values=[q-r['metrics']['A-Dice'] for q,r in zip(values,table[arm])]
        sample=(sw*z).sum(1)
        result[arm]=dict(per_seed=values,interval=np.percentile(sample,[2.5,97.5]).tolist())
    return result

def main():
    train=[];checks=[];table={};allvals={}
    completed=read(STATE/'workers.json')
    assert completed['done']=={str(i):0 for i in SEEDS} and not completed['running']
    for i in SEEDS:
        for t in range(1,7):
            r=read(statefile(i,t))
            verify(r,i,t)
            assert saved(i,t).is_file() and saved(i,t).stat().st_size>16000000
            train.append({k:v for k,v in r.items() if k!='history'})
    assert sum(r['steps'] for r in train)==71250
    for arm in ARMS:
        table[arm]=[];allvals[arm]=[]
        for i in SEEDS:
            if arm=='B':
                data,z,audit=reported(i)
                checks.extend(audit)
            else:
                data,z=old(arm,i)
            table[arm].append(data)
            allvals[arm].append(z)
    starts=[]
    for i in SEEDS:
        first,epoch=reference_log(i)
        lines=[]
        for p in sorted((ROOT/'logs').glob(f'??_{i}.log')):
            lines.extend(json.loads(z) for z in p.read_text().splitlines() if z.startswith('{"event": "first"'))
        item=next(z for z in reversed(lines) if z['stage']==1 and z['seed']==i)
        starts.append(dict(seed=i,first_loss_gap=abs(item['loss']-first['loss']),
                    epoch_one_loss_gap=abs(read(statefile(i,1))['history'][0][1]-epoch['sum_loss']),
                    first_domain_gap=table['B'][i-1]['matrix'][0][0]-table['D3'][i-1]['matrix'][0][0]))
    assert len(checks)==75 and sum(r['volumes'] for r in checks)==490
    info=dict(complete=True,domains=NAMES,test_counts=CASES,arms=table,training=train,
              checks=checks,repeat_pixels=sum(q['pixels'] for q in checks),
              changed_pixels=sum(q['changed_pixels'] for q in checks),
              max_case_gap_pp=max(q['max_gap_pp'] for q in checks),anchor_diagnostics=starts,
              resamples=RESAMPLES,uncertainty=bootstrap(allvals,table))
    write(ROOT/'summary'/'totals.json',info)
    print('complete',len(train),len(checks),info['changed_pixels'],info['max_case_gap_pp'])

if __name__=='__main__':
    main()
