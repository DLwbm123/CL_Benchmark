"""Read the six-domain matrix and compare against the three shared-anchor baselines."""
from pathlib import Path
import gc, math, json
from statistics import mean
import numpy as np
import torch
from workspace_io import init, emit, STATE, W, SEEDS, read, write
from continue_domain import config, source, core, network, expand, snapshot, legacy, phase_path

SIZES=(8,8,5,4,3,3)
ARMS=('D3','D4','D5','D6')
TAGS=['initial']+list(map(str,range(1,7)))

def old_dir(key,i):
    return source/('extensions' if key=='D5' else 'main' if i<4 else 'added')/f's{i}_{key}'

def evaluate(seed,heldout):
    cfg=config(seed)
    net=network(cfg)
    def row():
        return [core.evaluate(net,x,2,[1],cfg['eval_batch'],profile=True) for x in heldout]
    data={'initial':row()}
    for t in range(1,7):
        if t>1: expand(net,cfg)
        legacy.load_delta(net,snapshot(cfg,t))
        data[str(t)]=row()
    return data

def one(records,seed):
    assert set(records)==set(TAGS)
    matrix=[]
    for t in TAGS:
        row=records[t]
        assert len(row)==6
        vals=[]
        for j,item in enumerate(row):
            sets=item['blocks']
            assert len(sets)==SIZES[j] and all(len(s)==1 and 0<=s[0]<=1 for s in sets)
            score=100*mean(b[0] for b in sets)
            assert abs(score-100*item['score'])<1.e-6
            vals.append(score)
        matrix.append(vals)
    diag=[matrix[i+1][i] for i in range(6)]
    bwt=[matrix[-1][i]-diag[i] for i in range(5)]
    future=[matrix[i][j] for i in range(1,6) for j in range(i,6)]
    ef=[matrix[i][j]-matrix[0][j] for i in range(1,6) for j in range(i,6)]
    assert len(future)==len(ef)==15 and min(diag)>0
    metrics={'A-Dice':mean(matrix[-1]),'BWT':mean(bwt),
              'BWTR':100*mean(bwt[i]/diag[i] for i in range(5)),
              'initial_learning':mean(diag),'future':mean(future),'E-FWT':mean(ef)}
    return dict(seed=seed,metrics=metrics,matrix=matrix)

def collect(keys=ARMS):
    table={}; cases={};gaps=[]
    for key in keys:
        rows=[];scores=[]
        for i in SEEDS:
            p=W/'private'/f'd{i}.json' if key=='D6' else old_dir(key,i)/'test.private.json'
            records=read(p)
            row=one(records,i)
            if key!='D3':
                anchor=table['D3'][i-1]['matrix']
                gaps.extend(abs(r-s) for t in (0,1) for r,s in zip(row['matrix'][t],anchor[t]))
            rows.append(row)
            scores.append([100*np.asarray(d['blocks'],dtype=float).reshape(-1) for d in records['6']])
        table[key]=rows
        cases[key]=[np.stack([s[j] for s in scores]) for j in range(6)]
    assert max(gaps)<.01, max(gaps)
    return table,cases,max(gaps)

def uncertainty(cases,table):
    rng=np.random.default_rng(20261214)
    sw=rng.multinomial(5,[.2]*5,20000)/5
    pw=[rng.multinomial(n,[1/n]*n,20000)/n for n in SIZES]
    result={}
    for key in ARMS:
        z=np.zeros((20000,5))
        for j,case in enumerate(cases['D6']):
            value=case if key=='D6' else case-cases[key][j]
            z+=pw[j]@value.T/6
        dist=(sw*z).sum(1)
        vals=[r['metrics']['A-Dice'] for r in table['D6']]
        if key!='D6':
            vals=[v-r['metrics']['A-Dice'] for v,r in zip(vals,table[key])]
        result[key]=dict(per_seed=vals,interval=np.percentile(dist,[2.5,97.5]).tolist())
    return result

def initial_record(i):
    p=old_dir('D3',i)
    with (p/'run.log').open() as f:header=json.loads(f.readline())
    assert header['event']=='ready'
    original=read(p/'summary.json')
    assert sum(original['trainable'].values())==header['trainable_params']
    return dict(original['stages'][0],total_params=header['total_params'],
                trainable_params=header['trainable_params'])

def run():
    assert read(STATE/'d_train.json')['complete']
    init()
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    heldout=[core.Data('domain',j,'test') for j in range(6)]
    assert tuple(len(data.blocks) for data in heldout)==SIZES
    for i in SEEDS:
        dest=W/'private'/f'd{i}.json'
        if not dest.is_file():
            answer=evaluate(i,heldout)
            one(answer,i)
            write(dest,answer)
        emit(event='evaluated',seed=i)
        gc.collect()
        torch.cuda.empty_cache()
    table,cases,err=collect()
    audit=[]
    for i in SEEDS:
        cfg=config(i)
        records=[initial_record(i)]
        records.extend(read(phase_path(cfg,t)) for t in range(2,7))
        for j,r in enumerate(records):
            assert r['stage']==j+1 and r['name']==heldout[j].name
            assert r['steps']==50*math.ceil(r['train_slices']/8)
            assert r['total_params']==91081264+j*294912 and r['trainable_params']==4220640
            if j>=2:
                vals=[z[2] for z in r['history']]
                assert len(vals)==50 and vals.index(max(vals))+1==r['selected_epoch']
                assert r['zero_branch_error']<=1e-5 and r['frozen_tensors_checked']==48*j
            audit.append(dict(seed=i,**{k:r[k] for k in ['stage','name','steps','selected_epoch','val',
                   'train_slices','total_params','trainable_params']}))
    out=dict(complete=True,arms=table,domains=[z.name for z in heldout],test_counts=SIZES,
             paired_resamples=20000,uncertainty=uncertainty(cases,table),
             max_anchor_difference=err,training=audit)
    write(W/'summary/domain.json',out)
    emit(event='complete',checked_stages=len(audit))
if __name__=='__main__':
    run()
