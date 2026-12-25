"""Check matched seed, case order and voxel counts locally in the data environment.
The only outputs are aggregates. No GPU access or model invocation is required.
"""
from pathlib import Path
from statistics import mean
import json, math
def rd(path):
    return json.loads(Path(path).read_text())
COUNTS={'val':[2,2,4,2,4,3],'test':[3,3,8,4,8,5]}
REGIONS=dict(first=[(0,0)],acquisition=[(k,k) for k in range(6)],old5=[(4,k) for k in range(5)],
             old6=[(5,k) for k in range(5)],final=[(5,k) for k in range(6)])
def pool(site):
    assert all(0<=t<=min(p,g) and g>0 and p+g-t<=n for t,p,g,n in site)
    return dict(dice=mean(200*t/(p+g) for t,p,g,_ in site),
                recall=mean(100*t/g for t,p,g,_ in site),
                fp_over_gt=mean(100*(p-t)/g for t,p,g,_ in site),
                volume_ratio=mean(p/g for _,p,g,_ in site))
def aligned(path,m,v,s,split):
    name=f'{m}_{v}_{s}.{split}.json'
    raw=rd(path/'private'/name)
    row=rd(path/'results'/(name if split=='val' else f'{m}_{s}.test.json'))
    assert row['seed']==s and row['split']==split and row['updates']==42750
    assert row['config']['method']==m and row['config']['variant']==v
    stages=raw['stages']['slice']
    initial=raw['initial']['slice']
    assert len(stages)==6
    target=[[case[2:] for case in site] for site in initial]
    assert [len(site) for site in target]==COUNTS[split]
    features=[]
    for k,sites in enumerate(stages+[initial]):
        assert [[case[2:] for case in site] for site in sites]==target
        stats=[pool(site) for site in sites]
        expected=row['values']['slice']['matrix'][k] if k<6 else row['values']['slice']['initial']
        assert all(abs(x['dice']-y)<1.e-6 for x,y in zip(stats,expected))
        features.append(stats)
    agg={region:{f:mean(features[i][j][f] for i,j in pairs) for f in features[0][0]} for region,pairs in REGIONS.items()}
    patients=[[200*t/(p+g) for t,p,g,_ in site] for site in stages[-1]]
    return agg,initial,patients
def paired(new,control):
    import numpy as np
    rng=np.random.default_rng(20261212)
    w=rng.multinomial(5,[.2]*5,20000)/5
    site_draws=[];means=[]
    for j,n in enumerate(COUNTS['test']):
        z=np.array([np.subtract(a[j],b[j]) for a,b in zip(new,control)])
        assert z.shape==(5,n)
        patients=rng.multinomial(n,[1/n]*n,20000)/n
        site_draws.append(np.einsum('ij,jk,ik->i',w,z,patients))
        means.append(z.mean(axis=1))
    delta=np.mean(means,axis=0)
    return dict(delta=delta.tolist(),mean=float(delta.mean()),sd=float(delta.std(ddof=1)),
                interval=np.percentile(np.mean(site_draws,axis=0),[2.5,97.5]).tolist())
def inspect(path,split):
    assert split in COUNTS
    old=path.parent/'20261223_03'
    lock=rd(path/'state/locked.json')
    assert lock['finalized']
    if split=='test':assert rd(path/'state/control.json')['status']=='complete'
    seeds=[17,23] if split=='val' else [1,2,3,4,5]
    report={};selected={}
    for m,cfg in lock['choices'].items():
        v=cfg['variant']
        samples={1:[],8:[]}
        results={}
        weights=(1,8) if split=='val' or cfg['fg']==8 else (1,)
        for s in seeds:
            reference=None
            for fg in weights:
                a,start,final=aligned(old if fg==1 else path,m,v,s,split)
                if reference is None:reference=start
                else:assert start==reference
                results.setdefault(str(fg),[]).append(a)
                samples[fg].append(final)
        for fg,runs in list(results.items()):
            results[fg]={window:{f:mean(r[window][f] for r in runs) for f in runs[0][window]} for window in REGIONS}
        report[m]=results
        if split=='test':
            selected[m]=samples[cfg['fg']]
            if cfg['fg']==8:results['paired']=paired(samples[8],samples[1])
    if split=='test':report['between_selected']=paired(selected['cauaug'],selected['ted'])
    return report
if __name__=='__main__':
    print(json.dumps({split:inspect(Path.cwd(),split) for split in ('val','test')},allow_nan=False))
