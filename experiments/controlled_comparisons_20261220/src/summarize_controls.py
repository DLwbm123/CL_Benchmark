"""Reconstruct additional comparisons from per-seed data without patient-level inputs."""
from pathlib import Path
from statistics import mean, stdev
import json, csv, ast
from math import isclose
from collections import defaultdict

root=Path(__file__).resolve().parents[1]
def check(a,b):
    assert isclose(float(a),float(b),abs_tol=1.e-6),(a,b)
def load(p):return json.loads(p.read_text())
def write(folder,file,rows):
    with (folder/file).open('w',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0].keys())
        out.writeheader();out.writerows(rows)
def estimate(xs):
    assert len(xs)==5
    return dict(mean=mean(xs),sd=stdev(xs))
def independent_reference():
    nodes=ast.parse((root/'src/regular.py').read_text()).body
    return next(ast.literal_eval(n.value) for n in nodes if isinstance(n,ast.Assign) and any(isinstance(a,ast.Name) and a.id=='REFERENCE' for a in n.targets))
def class_scores():
    loc=root/'results/class'
    rows=load(loc/'cells.json')
    ref=independent_reference()
    assert len(rows)==20
    by_method={};outputs=[]
    for r in rows:
        method,seed,loss=r['method'],r['seed'],r['current_loss']
        assert method in ['Online EWC','SI'] and loss in ['CE','UCE'] and 1<=seed<=5
        key=(method,seed,loss)
        assert key not in by_method
        by_method[key]=r
        stages=r['stages']
        assert [q['stage']for q in stages]==[1,2,3]
        assert [len(q['local'])for q in stages]==[1,2,3]
        for t,z in enumerate(stages):
            assert len(z['whole'])==7
            check(z['seen'],mean(z['whole'][:[3,5,7][t]]))
        diag=[q['local'][-1] for q in stages]
        f=stages[-1]['local'];fg=stages[-1]['whole']
        expected=dict(A_Dice=mean(f),FG7=mean(fg),Old5=mean(fg[:5]),New2=mean(fg[5:]),
                      RMA=mean(x/y for x,y in zip(diag[1:],ref[seed-1])),
                      BWTR=100*mean(x/y-1 for x,y in zip(f[:-1],diag[:-1])if y>0))
        for k,v in expected.items():check(r['metrics'][k],v)
        outputs.append(dict(method=method,seed=seed,current_loss=loss,**expected))
    lookup={(r['method'],r['loss'],r['metric']):r for r in load(loc/'regular_summary.json')}
    summary=[]
    for m in ['Online EWC','SI']:
        pairs=[(by_method[m,s,'CE'],by_method[m,s,'UCE'])for s in range(1,6)]
        assert all(a['stages'][0]==b['stages'][0] for a,b in pairs)
        for metric in ['A_Dice','BWTR','RMA','FG7','Old5','New2']:
            ce,uce=zip(*[(a['metrics'][metric],b['metrics'][metric])for a,b in pairs])
            diff=[b-a for a,b in zip(ce,uce)]
            for tag,v in [('CE',ce),('UCE',uce),('UCE minus CE',diff)]:
                stats=estimate(v)
                for key,val in stats.items():check(lookup[m,tag,metric][key],val)
                summary.append(dict(method=m,measure=metric,loss=tag,**stats,positive_count=sum(i>0 for i in v) if tag=='UCE minus CE'else ''))
    write(loc,'by_seed.csv',outputs)
    write(loc,'summary.csv',summary)
    print('Checked 20 cells and 60 stage summaries, including shared acquisition checkpoints.')
    return summary
def masks():
    loc=root/'results/masks'
    rows=load(loc/'pairs.json')
    assert len(rows)==15
    data={};outputs=[]
    for row in rows:
        key=row['method'],row['seed']
        assert key not in data
        data[key]=row['scores']
        assert set(data[key])=={'00','01','10','11'}
        for cell,v in data[key].items():
            z=v['matrix'];assert len(z)==6 and all(len(r)==6 for r in z)
            check(v['A_Dice'],mean(z[-1]))
            check(v['BWTR'],100*mean(z[-1][k]/z[k][k]-1 for k in range(5) if z[k][k]>0))
            outputs.append(dict(method=key[0],seed=key[1],train=cell[0],score=cell[1],A_Dice=v['A_Dice'],BWTR=v['BWTR']))
    raw={(r['method'],r['comparison'],r['metric']):r for r in load(loc/'label_summary.json')}
    summaries=[]
    for m in ('sgd','ewc','er'):
        for metric in ('A_Dice','BWTR'):
            v={t:[data[m,s][t][metric] for s in range(1,6)] for t in ['00','01','10','11']}
            for tag in ['00','01','10','11']:
                summaries.append(dict(method=m,measure=metric,condition=tag,**estimate(v[tag])))
            for x,y in [('11','00'),('01','00'),('11','01'),('10','00')]:
                name=f'{x}-{y}'
                scores=estimate([i-j for i,j in zip(v[x],v[y])])
                for k,b in scores.items():check(raw[m,name,metric][k],b)
                summaries.append(dict(method=m,measure=metric,condition=name,**scores))
    write(loc,'by_seed.csv',outputs)
    write(loc,'summary.csv',summaries)
    print('Checked 15 pairs and 60 training and scoring combinations.')
    return summaries
def same_weights():
    loc=root/'results/validation'
    raw=load(loc/'validation_bn.json')
    assert len(raw['rows'])==10
    table=[];summary=[];values=defaultdict(list)
    for row in raw['rows']:
        m,s=row['method'],row['seed']
        assert m in ('ted','cauaug') and 1<=s<=5 and row['split']=='val'
        assert [z['sites'] for z in row['stages']]==[[1],[2],[3],[4],[1,2,3,4,5],[1,2,3,4,5,6]]
        for tag in ['slice','frozen']:
            stages=[v[tag]for v in row['stages']]
            a=[v[-1]for v in stages]
            check(row['metrics'][tag]['acquisition'],mean(a))
            check(row['metrics'][tag]['final'],mean(stages[-1]))
            check(row['metrics'][tag]['old_acquisition'],mean(a[:5]))
            check(row['metrics'][tag]['before'],mean(stages[-2]))
            check(row['metrics'][tag]['after'],mean(stages[-1][:5]))
            check(row['metrics'][tag]['last_change'],mean(stages[-1][:5])-mean(stages[-2]))
        for mode,metrics in row['metrics'].items():
            for name,v in metrics.items():
                if mode=='difference':check(v,row['metrics']['slice'][name]-row['metrics']['frozen'][name])
                values[m,mode,name].append(v)
            table.append(dict(method=m,seed=s,mode=mode,**metrics))
    for (m,mode,name),v in sorted(values.items()):
        stats=estimate(v)
        for k,val in stats.items():check(raw['summary'][m][mode][name][k],val)
        summary.append(dict(method=m,mode=mode,metric=name,**stats))
    write(loc,'by_seed.csv',table)
    write(loc,'summary.csv',summary)
    print('Checked 10 within-checkpoint validation pairs.')
    return summary
if __name__=='__main__':
    class_scores()
    masks()
    same_weights()
