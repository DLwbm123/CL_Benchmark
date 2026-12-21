"""Apply the manuscript's positive-acquisition index set to the full stored matrix."""
from common import *
import statistics as st
def retention(final,diag):
    eligible=diag[:-1]>0
    if not eligible.any():return None
    return float(100*(final[:-1][eligible]/diag[:-1][eligible]-1).mean())
def finalize():
    if not P('state/worker.done').exists():return
    lock=read('state/locked.json')
    output={}
    for method,rec in lock.items():
        observed=[]
        for seed in range(1,6):
            path=P('results')/(f"{method}_{seed}_{rec['lambda']:g}.json")
            row=read(path)
            assert row['split']=='test' and row['steps']==42750
            z=np.array(row['matrix'])
            assert z.shape==(6,6)
            eligible=int((z.diagonal()[:-1]>0).sum())
            ms=dict(row['metrics'])
            ms['BWTR']=retention(z[-1],z.diagonal())
            observed.append(dict(seed=seed,metrics=ms,eligible=eligible))
        summary={}
        for metric in observed[0]['metrics']:
            v=[r['metrics'][metric] for r in observed]
            summary[metric]=dict(mean=st.mean(v),sd=st.stdev(v)) if None not in v else None
        output[method]=dict(summary=summary,results=observed)
    save('results/domain_final.json',output)
