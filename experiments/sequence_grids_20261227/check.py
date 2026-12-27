"""Check complete final-model coverage and consistency with earlier aggregate records."""
from pathlib import Path
import json

def read(p):
    return json.loads(p.read_text())

def ident(r):
    return tuple(r[k] for k in ('group','method','stage','dataset','seed'))

def audit(root):
    plan=read(root/'plan.json')
    data=read(root/'results/aggregate.json')
    wanted={(j,k,t,d,seed) for j,t,n,seed in [('D',6,6,4),('C',3,1,2),('O',4,4,3)]
            for k in plan['methods'][j] for d in range(n)}
    assert len(wanted)==len(data)==99 and {ident(r) for r in data}==wanted
    fresh=[r for r in data if not r['reused']]
    assert len(fresh)==14 and sum(r['slices']for r in fresh)==3977
    assert {ident(r)for r in fresh}==({('D',k,6,d,4) for k in ('gem','gpm')for d in (0,1,2,4,5)} |
                                         {('O','der',4,d,3)for d in range(4)})
    assert all(r['passed'] and r['max_error_pp']<=1e-7 and
               abs(r['score']-r['archive'])<=r['max_error_pp']+1e-10 for r in data)
    prev=[root.parent/q/'results/aggregate.json' for q in ('qualitative_20261227','final_grids_20261227')]
    if all(f.is_file()for f in prev):
        earlier={ident(row):row for f in prev for row in read(f)}
        for r in data:
            if not r['reused']:continue
            s=earlier[ident(r)]
            assert abs(r['score']-s['score'])<1e-7 and r['slices']==s['slices']
    print('99 final-model comparisons, 85 reused and 14 added.')
    print('The 14 added groups cover',sum(r['slices'] for r in fresh),'slice predictions.')
    print('Maximum absolute error in percentage points',max(r['max_error_pp'] for r in data))

if __name__=='__main__':
    audit(Path(__file__).resolve().parent)
