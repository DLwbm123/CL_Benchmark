"""Local verification for a single precommitted six-site run. No connection or manuscript write."""
from pathlib import Path
from statistics import mean,stdev
from math import isclose,isfinite
import ast,json,sys,runpy
home=Path(__file__).resolve().parent
def read(path):
    return json.loads((home/path).read_text())
def same(a,b):
    if not isclose(a,b,abs_tol=1e-6,rel_tol=1e-8):
        raise ValueError((a,b))
def calc(mat,initial,s):
    assert len(mat)==len(initial)==6 and all(len(row)==6 for row in mat)
    assert all(0<=v<=100 for row in mat+[initial] for v in row)
    baseline=ast.literal_eval(next(line[4:] for line in (home/'src/worker.py').read_text().splitlines() if line.startswith('REF=')))[s-1]
    diag=[mat[i][i] for i in range(6)]
    earlier=[i for i in range(5) if diag[i]>0]
    assert earlier and min(baseline)>0
    return dict(final=mean(mat[-1]),acquisition=mean(diag),old6=mean(mat[-1][:5]),
        BWTR=100*mean((mat[-1][i]-diag[i])/diag[i] for i in earlier),
        RMA=mean(diag[i]/baseline[i-1] for i in range(1,6)),
        E_FWT=mean(mat[i][j]-initial[j] for i in range(5) for j in range(i+1,6)))
def report():
    assert read('state/control.json')['status']=='complete'
    summary=read('results/summary.json')
    lock=read('state/locked.json')
    assert lock['finalized'] and lock['dev']==[17,23] and lock['choices']==summary['choices']
    rule=runpy.run_path(str(home/'src/decision.py'))
    def get(m,v,s,mode):
        r=read(f'results/{m}_{v}_{s}.val.json')
        assert r['config']==rule['recipe'](m,v) and r['seed']==s and r['updates']==42750 and r['split']=='val'
        return r['values'][mode]
    selections={m:rule['choose'](m,get) for m in ('ted','cauaug')}
    assert selections==lock['choices']
    rows=[]
    for key,label,drr in [('ted','TED','0'),('cauaug','CauAug','1.000')]:
        scores=[]
        cfg=selections[key]
        for s in range(1,6):
            r=read(f'results/{key}_{s}.test.json')
            assert r['config']==cfg and r['seed']==s and r['updates']==42750 and r['split']=='test'
            m=r['values'][cfg['mode']]
            d=calc(m['matrix'],m['initial'],s)
            for name,value in d.items():
                same(value,m[name])
                same(value,summary['methods'][key][name]['seeds'][s-1])
            scores.append(d)
        fields={}
        for name in scores[0]:
            xs=[d[name] for d in scores]
            a,b=mean(xs),stdev(xs)
            same(a,summary['methods'][key][name]['mean'])
            same(b,summary['methods'][key][name]['sd'])
            fields[name]=(r'\res{%.3f}{%.3f}' if name=='RMA' else r'\res{%.2f}{%.2f}')%(a,b)
        rows.append(' & '.join([label]+[fields[x] for x in ['final','BWTR','RMA','E_FWT']]+['0',drr])+r' \\')
    return '\n'.join(rows)
if __name__=='__main__':
    print(report())
