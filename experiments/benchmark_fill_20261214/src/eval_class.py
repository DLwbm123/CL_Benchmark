"""Test all five replicas under the previously frozen Class-CL scorer."""
import gc, os
from statistics import mean
from pathlib import Path
import numpy as np
from workspace_io import W, STATE, write, read, init, emit, SEEDS
from continue_class import checked, restore, core, FRESH
from analyse import per_seed
from verify import check_row
PRIOR=Path(os.environ['ARCHIVE_PATH'])/'private'

def evaluate(seed,payload):
    record=dict(group='extra_lgkd',method='lgkd',seed=seed,split='test',stages=[],whole=None,parameters=[],errors={})
    for t in range(3):
        model=restore(seed,t).cuda().eval()
        record['parameters'].append(sum(p.numel() for p in model.net.parameters()))
        record['stages'].append([core.score(model,'lgkd',j,payload) for j in range(t+1)])
        if t==2:
            model.WHS=True
            record['whole']=core.score(model,'lgkd',3,payload)
        del model
    assert record['parameters']==[2916008]*3
    return record

def summarize():
    stats=dict(cells=0,stages=0,whole=0)
    truth={};rows=[];changes=[];audit=[]
    for seed in SEEDS:
        a=read(W/'private'/f'c{seed}.json')
        assert a['seed']==seed and not a['errors']
        b=core.reduced(a)
        local=check_row(a,b,stats,truth)
        reference=read(PRIOR/f'rma_{seed}.json')
        assert reference['seed']==seed and reference['split']=='test' and not reference['errors']
        scores=per_seed(b,core.reduced(reference))
        d=b['d']
        scores['BWT']=mean(d[2][j]-d[j][j] for j in (0,1))
        counts=np.asarray(a['whole']['cases'])[:,1:,:]
        fg=200*counts[:,:,0]/counts[:,:,1:].sum(2)
        scores.update(old5=float(fg[:,:5].mean()),new2=float(fg[:,5:].mean()))
        assert abs(scores['foreground']-fg.mean())<1.e-8
        stats_guard=checked(seed,2)['model']['_extra_state']['knowledge']['guard_stats']
        rows.append(dict(seed=seed,matrix=d,metrics=scores,structures=fg.mean(0).tolist(),guard=stats_guard))
        old=read(PRIOR/f'extra_lgkd_{seed}.json')
        assert old['seed']==seed and old['split']=='test'
        for t in range(3):
            if t in FRESH.get(seed,()):continue
            for j in range(t+1):
                old_item=old['stages'][t][j]
                np.testing.assert_array_equal(np.asarray(old_item['cases'])[:,:,2],truth[j])
                changes.append(abs(d[t][j]-old_item['dice']))
        if seed in (3,4,5):
            changes.extend(abs(a['whole'][k]-old['whole'][k]) for k in ('fg','wcd'))
        audit.append(np.column_stack([local,fg.mean(1)]))
    assert stats==dict(cells=30,stages=15,whole=5)
    assert len(changes)==28
    # Identical archived states run through the same FP32 evaluator.
    assert max(changes)<.01, max(changes)
    values=np.stack(audit)
    rng=np.random.default_rng(20261214)
    sw=rng.multinomial(5,[.2]*5,20000)/5
    pw=rng.multinomial(9,[1/9]*9,20000)/9
    dist=(sw[:,:,None]*pw[:,None,:]).reshape(-1,45)@values.reshape(45,2)
    ranges={m:np.percentile(dist[:,j],[2.5,97.5]).tolist() for j,m in enumerate(('A-Dice','foreground'))}
    result=dict(complete=True,replicas=rows,verification=stats,shared_tests=9,paired_resamples=20000,
                intervals=ranges,reused_values=len(changes),max_replay_difference=max(changes))
    write(W/'summary'/'class.json',result)
    return result

def run():
    assert read(STATE/'c_train.json')['complete']
    core.init()
    payload=core.inputs()
    for seed in SEEDS:
        dest=W/'private'/f'c{seed}.json'
        if not dest.is_file():
            record=evaluate(seed,payload)
            write(dest,record)
        emit(event='evaluated',seed=seed)
        gc.collect()
    result=summarize()
    emit(event='complete',checks=result['verification'])

if __name__=='__main__':
    run()
