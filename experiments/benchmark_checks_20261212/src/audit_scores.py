"""Calculate the metrics independently from integer counts and retain aggregate scores only."""
import numpy as np
import json, os, itertools, math, statistics
from pathlib import Path
from resample import B, RANDOM, SEEDS, MED, SIZES, Panel, score, read, save

blocks={'medical':(['ted','cauaug'],MED,('micro','case')),
        'ordering':(['sgd','ewc','er'],SEEDS,('legacy','case')),
        'repaired':(['lwf'],SEEDS,('legacy','case'))}
orders={'medical':[[0,1,2,3,4,5]],'ordering':[[0,1,2,3,4,5],[5,4,3,2,1,0],[2,4,5,3,0,1]],
        'repaired':[[0,1,2,3]]}
names={'medical':['medical'],'ordering':['default','reverse','alternate'],'repaired':['organ']}
avg=statistics.mean
def scalar(rows,channel):
    if channel=='micro':
        return 200*sum(a for a,p,g,n in rows)/sum(p+g for a,p,g,n in rows)
    if channel=='case':
        return avg([200*a/(p+g) for a,p,g,n in rows])
    if channel=='legacy':
        def one(a,p,g,n):
            background=n-p-g+a
            return 50*((2*a+1e-5)/(p+g+1e-5)+(2*background+1e-5)/(2*n-p-g+1e-5))
        return avg([one(*r) for r in rows])
    raise KeyError(channel)
def measures(mat,order,base):
    n=len(order)
    diag=[mat[t][site] for t,site in enumerate(order)]
    final=[mat[-1][site] for site in order]
    old=final[:-1]
    ret=dict(A=avg(final),old=avg(old),initial_skill=avg(diag),
             BWT=avg(old)-avg(diag[:-1]))
    if min(diag[:-1])>0:
        ret['BWTR']=100*(avg([v/d for v,d in zip(old,diag[:-1])])-1)
    if section=='medical':
        ret['final_minus_prepeak']=avg([final[j]-max(mat[t][k] for t in range(j,n-1)) for j,k in enumerate(order[:-1])])
    if section=='ordering':
        raw=[[mat[i][k] for i in range(j)] for j,k in enumerate(order) if j]
        ret['future_absolute']=avg(sum(raw,[]))
        if base:
            by=[[v-base[order[i+1]] for v in g] for i,g in enumerate(raw)]
            ret.update(E_FWT=avg(sum(by,[])),FWT=avg([g[-1] for g in by]),equal_domain_E_FWT=avg([avg(g) for g in by]))
    return ret

def getrows(k,m,s):
    if section=='medical':name=f'{m}_{s}_test'
    if section=='repaired':name=f'organ_stable_{s}'
    if section=='ordering':name=f'o{k}_{m}_{s}'
    row=read('private/'+name+'.json')
    assert row['method']==m and row['seed']==s
    return row
def update(x,y):
    global tests,error
    assert math.isfinite(x) and math.isfinite(y)
    error=max(error,abs(x-y));tests+=1
    assert abs(x-y)<1e-8,(x,y)
def sample_check(key,method,arms,ordidx):
    # Regenerate the paired patient and seed samples by explicit indexing.
    # Check both the nonlinear volume Dice and its paired interval.
    draws=np.random.default_rng(RANDOM)
    sites=[draws.integers(0,n,(B,n)) for n in sizes]
    seeds=draws.integers(0,5,(B,5))
    panel=Panel(arms,sizes)
    computed={}
    for m in arms:
        final=[getrows(ordidx,m,i)['stages'][-1] for i in training]
        subset=[]
        for j,n in enumerate(sizes):
            xs=np.asarray([z[j] for z in final],float)
            direct=score(xs,panel.W[j],key)
            for b in (0,7,B//2,B-1):
                for s in range(5):
                    update(scalar(xs[s,sites[j][b]].tolist(),key),direct[b+1,s])
            v=xs[:,sites[j]].transpose(1,0,2,3)
            if key=='micro':
                tp,p,g,n=np.moveaxis(v.sum(axis=2),-1,0)
                subset.append(200*tp/(p+g))
            else:
                one=np.array([[scalar([r],key) for r in row] for row in xs.tolist()])
                subset.append(one[:,sites[j]].mean(2).T)
            del v
        computed[m]=np.mean(subset,axis=0)
    sample={}
    for m,v in computed.items():
        sample[m]=np.take_along_axis(v,seeds,axis=1).mean(1)
        rec=method['arms'][m] if section!='repaired' else method
        for label,draw in [('patient_95',v.mean(1)),('crossed_95',sample[m]),('seed_95',np.asarray(rec['values'])[seeds].mean(1))]:
            for x,y in zip(np.percentile(draw,[2.5,97.5]),rec[label]):update(x,y)
    for left,right in itertools.combinations(arms,2):
        expected=method['pairs'][right+'-'+left]
        for x,y in zip(np.percentile(sample[right]-sample[left],[2.5,97.5]),expected['crossed_95']): update(x,y)
    if section!='repaired':
        a=np.column_stack([sample[m] for m in arms])
        best=(abs(a.max(1,keepdims=True)-a)<1e-12).astype(float)
        for m,v in zip(arms,(best/best.sum(1,keepdims=True)).mean(0)):
            update(v,method['ranking']['cross_winner_share'][m])

section=os.environ['SECTION']
arms,training,channels=blocks[section]
sizes=SIZES if section!='repaired' else [10,4,7,30]
summary=read('summary/'+section+'.json')
error=0.;tests=0
matrices=[];gaps=[];cells=0
for j,(group,order) in enumerate(zip(names[section],orders[section])):
    for m in arms:
        for ix,s in enumerate(training):
            item=getrows(j,m,s)
            raw=item['stages']
            assert len(raw)==len(order)
            for a,row in enumerate(raw):
                assert [len(z) for z in row]==(sizes if section=='ordering' else sizes[:a+1])
                assert all(sum(g for tp,p,g,n in group_)>0 for group_ in row)
            cells+=sum(map(len,raw))
            record=dict(order=group,sequence=[i+1 for i in order],method=m,seed=s,
                        source=item.get('source','locked' if section=='medical' else 'corrected'),channels={})
            if section=='ordering' and item['source']=='archive':gaps.append(100*item['legacy_error'])
            for key in channels:
                base=None
                if section=='ordering' and item['source']=='new':
                    base=[scalar(v,key) for v in read(f'private/initial_{s}.json')]
                mat=[[scalar(c,key) for c in row] for row in raw]
                endpoints=measures(mat,order,base)
                record['channels'][key]=dict(matrix=mat,initial=base)
                if section=='repaired':stored=summary['organ'][key]
                elif section=='medical':stored=summary['channels'][key]
                else:stored=summary['channels'][key]['by_order'][group]
                for metric,v in endpoints.items():
                    rr=stored[metric] if section=='repaired' else stored[metric]['arms'][m]
                    update(v,rr['values'][ix])
            matrices.append(record)
    for key in channels:
        cur=(summary['organ'][key] if section=='repaired' else summary['channels'][key])
        if section=='ordering':cur=cur['by_order'][group]
        sample_check(key,cur['A'],arms,j)
out=dict(numeric_checks=tests,max_error=error,seed_order_runs=len(matrices),stage_task_cells=cells,
         max_archive_delta_pp=max(gaps) if gaps else None,rows=matrices)
save('summary/'+section+'_matrices.json',out)
print('PASS',section,tests,error,len(matrices),cells)
