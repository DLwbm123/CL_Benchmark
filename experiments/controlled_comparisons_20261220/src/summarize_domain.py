"""Recompute per-seed and per-site summaries from aggregate (no patient) records."""
import json, csv, statistics as st
from pathlib import Path
from collections import defaultdict
from math import isclose
SITE=['BIDMC','HK','ISBI','UCL','ISBI_1.5','I2CVB']
root=Path(__file__).resolve().parents[1]/'results'/'domain'
def read(file):return json.loads((root/file).read_text())
def dump(name, rows):
    with (root/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def near(a,b):
    assert isclose(float(a),float(b),abs_tol=1e-6),(a,b)
def aggregate(a,f,ref):
    valid=[i for i in range(5) if a[i]>0]
    return dict(A_Dice=st.mean(f),acquisition=st.mean(a),old_initial=st.mean(a[:5]),
                old_final=st.mean(f[:5]),old_change_pp=st.mean(f[:5])-st.mean(a[:5]),
                BWTR=100*st.mean(f[i]/a[i]-1 for i in valid),RMA=st.mean(a[i]/ref[i]for i in range(1,6)))
def summarize():
    old=defaultdict(list)
    with (root/'reference.csv').open(encoding='utf-8') as file:
        for r in csv.DictReader(file):old[r['method'],int(r['seed'])].append(r)
    records=[];sites=[];ref={};matrices=[]
    def add(method,model,seed,a,f,values,prior):
        records.append(dict(method=method,backbone=model,seed=seed,**values))
        for i in range(6):
            sites.append(dict(method=method,backbone=model,seed=seed,site=SITE[i],acquisition=a[i],
                        final=f[i],final_minus_acquisition=f[i]-a[i],before_last=prior[i] if prior is not None and i<5 else '',
                        change_last_update=f[i]-prior[i] if prior is not None and i<5 else ''))
    for (method,seed),items in old.items():
        rows=sorted(items,key=lambda q:int(q['task']))
        assert [int(q['task']) for q in rows]==list(range(1,7))
        a=[float(t['acquisition'])for t in rows];f=[float(t['final'])for t in rows]
        base=[None]+[float(t['independent'])for t in rows[1:]]
        if method=='Sequential':ref[seed]=base
        values=aggregate(a,f,base)
        for metric in ['A_Dice','BWTR','RMA']:near(values[metric],rows[0][metric])
        values['E_FWT']=float(rows[0]['E_FWT'])
        add(method,rows[0]['model'],seed,a,f,values,None)
    assert sorted(ref)==[1,2,3,4,5]
    formal=read('domain_final.json')
    choice=read('locked.json')
    for name in ['TED','CauAug']:
        key=name.lower()
        validation=read(key+'_validation.json')
        assert len(validation)==3 and all(t['seed']==17 and t['split']=='val' for t in validation)
        best=max(validation,key=lambda t:t['metrics']['A_Dice'])['weight']
        near(best,choice[key]['lambda'])
        scores=read(key+'_test.json')
        assert [r['seed'] for r in scores]==[1,2,3,4,5]
        for run in scores:
            s=run['seed']
            assert run['split']=='test' and run['steps']==42750 and run['weight']==best
            baseline=run['initial']
            grid=run['matrix']
            assert len(grid)==6 and all(len(t)==6 for t in grid)
            a=[grid[j][j]for j in range(6)];f=grid[-1]
            v=aggregate(a,f,ref[s])
            v['E_FWT']=st.mean(grid[i][j]-baseline[j] for i in range(6) for j in range(i+1,6))
            for k,b in formal[key]['results'][s-1]['metrics'].items():near(v[k],b)
            add(name,'ResUNet',s,a,f,v,grid[-2])
            for j,row in enumerate([baseline]+grid):
                matrices.append(dict(method=name,seed=s,stage=j,trained_site='initial' if j==0 else SITE[j-1],**dict(zip(SITE,row))))
    summary=[]
    for method,model in dict.fromkeys((q['method'],q['backbone']) for q in records):
        group=[q for q in records if (q['method'],q['backbone'])==(method,model)]
        assert len(group)==5
        for metric in list(group[0])[3:]:
            vals=[q[metric]for q in group]
            mean=st.mean(vals);sd=st.stdev(vals)
            if model=='ResUNet' and method in ['TED','CauAug']:
                stored=formal[method.lower()]['summary']
                if metric in stored:
                    near(mean,stored[metric]['mean']);near(sd,stored[metric]['sd'])
            summary.append(dict(method=method,backbone=model,metric=metric,n=len(vals),mean=mean,sample_sd=sd))
    dump('by_seed.csv',records)
    dump('by_site.csv',sites)
    dump('summary.csv',summary)
    dump('matrix.csv',matrices)
    print('Verified',len(records),'seed records,',len(sites),'site records,',len(matrices),'matrix rows.')
    for m in ('TED','CauAug'):
        a=[x for x in records if x['method']==m and x['backbone']=='ResUNet']
        u=[x for x in records if x['method']==m and x['backbone']=='U-Net']
        for k in ('A_Dice','acquisition','old_initial','old_final','old_change_pp'):
            v=st.mean(z[k] for z in a);w=st.mean(z[k] for z in u)
            print(m,k,round(v,2),round(w,2),round(v-w,2))
        g=[r for r in matrices if r['method']==m and r['stage'] in (5,6)]
        z=[[st.mean(r[j] for j in SITE[:5]) for r in g if r['stage']==h]for h in (5,6)]
        print('old stages 5 and 6', [round(st.mean(u),2)for u in z], 'change:',[round(b-a,2)for a,b in zip(*z)])
if __name__=='__main__':summarize()
