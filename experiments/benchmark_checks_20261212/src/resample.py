"""Paired, stratified, crossed patient and seed resampling. Inputs never leave the data volume."""
import os,sys,json,math,statistics,itertools
from pathlib import Path as P
import numpy as np
B=20000; RANDOM=20261212
SEEDS=[1,2,3,4,5]
MED=[41,43,47,53,59]
SIZES=[3,3,8,4,8,5]
def read(p):return json.loads(P(p).read_text())
def save(p,a):
    p=P(p);t=p.with_suffix('.tmp')
    t.write_text(json.dumps(a,ensure_ascii=False,allow_nan=False)+'\n')
    t.replace(p)
def weights(n,rng):
    a=rng.integers(0,n,(B,n))
    counts=np.zeros((B,n),dtype=float)
    for k in range(n):counts[:,k]=(a==k).sum(1)
    assert (counts.sum(1)==n).all()
    return np.vstack([np.ones((1,n)),counts])/n
def quantiles(arr):
    return [float(r) for r in np.quantile(arr,[.025,.975])]
def dist(arr):
    x=np.asarray(arr,dtype=np.float64)
    assert np.isfinite(x).all()
    return dict(mean=float(x.mean()),sd=float(x.std(ddof=1)),values=x.tolist())
def change(arr):
    x=np.asarray(arr)
    return dict(**dist(arr),positive=int((x>1e-12).sum()),equal=int((np.abs(x)<=1.e-12).sum()),negative=int((x< -1.e-12).sum()))

class Panel:
    def __init__(self,names,sites=SIZES):
        self.names=names
        rng=np.random.default_rng(RANDOM)
        self.W=[weights(n,rng) for n in sites]
        self.seed=weights(5,rng)
    def cross(self,v):
        # rows are bootstrap draws including the original sample at index 0, columns are seeds
        assert v.shape==(B+1,5) and np.isfinite(v).all()
        return np.sum(v*self.seed,1)
    def interval(self,v,pair=False):
        raw=(change if pair else dist)(v[0])
        return dict(**raw,patient_95=quantiles(v[1:].mean(1)),
                    seed_95=quantiles(self.seed[1:]@v[0]),crossed_95=quantiles(self.cross(v)[1:]))
    def report(self,rows,sites=None):
        assert set(rows)==set(self.names)
        arm={m:self.interval(rows[m]) for m in self.names}
        diff={}
        for b,a in itertools.combinations(self.names,2):
            diff[a+'-'+b]=self.interval(rows[a]-rows[b],True)
        draws=np.stack([self.cross(rows[m])[1:] for m in self.names],1)
        means=np.array([rows[m][0].mean() for m in self.names])
        held=np.stack([rows[m][0] for m in self.names],1)
        def top(v):
            tied=(np.abs(v.max(1,keepdims=True)-v)<1e-12)
            return dict(zip(self.names,(tied/tied.sum(1,keepdims=True)).mean(0).tolist()))
        def sameorder(v):
            parts=[np.sign(v[:,i]-v[:,j])==np.sign(means[i]-means[j]) for i,j in itertools.combinations(range(len(self.names)),2)]
            return float(np.all(np.array(parts),axis=0).mean())
        ranking=dict(order=[self.names[q] for q in np.argsort(-means)],cross_winner_share=top(draws),
                     seed_winner_share=top(held),cross_exact_order=sameorder(draws),seed_exact_order=sameorder(held))
        if sites is not None:
            # files stay in natural domain order. Only the reported aggregation changes.
            sm=np.stack([sites[m] for m in self.names],axis=-1)
            assert sm.ndim==3 and np.allclose(sm.mean((0,1)),means)
            loo=(sm.sum(0).mean(0)-sm.mean(1))/(len(sm)-1)
            ranking['omit_one_winner_share']=top(loo)
            ranking['omit_one_exact_order']=sameorder(loo)
            for i,j in itertools.combinations(range(len(self.names)),2):
                diff[self.names[j]+'-'+self.names[i]]['omit_one_range']=[float(f(loo[:,j]-loo[:,i])) for f in (min,max)]
        return dict(arms=arm,pairs=diff,ranking=ranking)

def score(a,W,kind):
    # a is [seed x patient x (TP, positive prediction, positive reference, all pixels)]
    a=np.asarray(a,dtype=np.float64)
    assert a.shape==(5,W.shape[1],4)
    tp,pos,gt,n=np.moveaxis(a,2,0)
    assert (tp<=pos).all() and (tp<=gt).all() and (gt>0).all() and (n>=pos+gt-tp).all()
    if kind=='micro':
        return 200*(W@tp.T)/(W@(pos+gt).T)
    if kind=='legacy':
        per=50*((2*tp+1e-5)/(pos+gt+1e-5)+(2*(n-pos-gt+tp)+1e-5)/(2*n-pos-gt+1e-5))
    elif kind=='case':
        per=200*tp/(pos+gt)
    else:raise KeyError(kind)
    return W@per.T

def endpoints(final,first,order,allow_zero_draws=False):
    old=order[:-1]
    learned=np.stack([first[k] for k in old])
    last=np.stack([final[k] for k in old])
    assert np.min(learned[:,0])>0
    if not allow_zero_draws:assert np.min(learned)>0
    relative=np.divide(100*(last-learned),learned,out=np.full_like(learned,np.nan),where=learned>0)
    return dict(A=np.mean(final,axis=0),BWT=(last-learned).mean(0),
                BWTR=relative.mean(0),
                initial_skill=np.mean(first,axis=0),old=last.mean(0))
def combine(panel,rows,sites):
    metrics=list(rows[panel.names[0]])
    return {metric:panel.report({k:rows[k][metric] for k in panel.names},sites if metric=='A' else None) for metric in metrics}

def medical():
    panel=Panel(['ted','cauaug'])
    res=dict(seeds=MED,B=B,random=RANDOM,channels={},validation=read('state/medical_val.json'))
    assert read('state/medical_test.json')['count']==10
    src={m:[read('private/'+m+'_'+str(seed)+'_test.json') for seed in MED] for m in panel.names}
    for kind in ['micro','case']:
        metrics={};sites={}
        for m in panel.names:
            assert [d['seed'] for d in src[m]]==MED and all(d['split']=='test' and d['method']==m for d in src[m])
            def get(t,k):
                return score([d['stages'][t][k] for d in src[m]],panel.W[k],kind)
            final=[get(5,k) for k in range(6)]
            first=[get(k,k) for k in range(6)]
            metrics[m]=endpoints(final,first,list(range(6)))
            # larger means better for this negative of peak-to-final forgetting
            metrics[m]['final_minus_prepeak']=np.mean([final[k]-np.maximum.reduce([get(t,k) for t in range(k,5)]) for k in range(5)],axis=0)
            sites[m]=np.array([a[0] for a in final])
        res['channels'][kind]=combine(panel,metrics,sites)
    res['checks']={m:dict(epochs=[x['epochs'] for x in src[m]],n_patients=sum(SIZES),
                        zero_predictions=sum(int(sum(v[1] for v in site)==0) for r in src[m] for site in r['stages'][-1]),
                        zero_overlap_cases=sum(int(v[0]==0) for r in src[m] for site in r['stages'][-1] for v in site),
                        peak_mib=max(r['peak_mib'] for r in src[m])) for m in panel.names}
    save('summary/medical.json',res)

def ordering():
    panel=Panel(['sgd','ewc','er'])
    decision=read('state/source.json')
    names=['default','reverse','alternate'];orders=[[0,1,2,3,4,5],[5,4,3,2,1,0],[2,4,5,3,0,1]]
    res=dict(seeds=SEEDS,B=B,random=RANDOM,selection=decision,channels={},precision={})
    starts=[read(f'private/initial_{i}.json') for i in SEEDS]
    sources={}
    for j,name in enumerate(names):
        sources[name]={}
        for method in panel.names:
            rows=[read(f'private/o{j}_{method}_{s}.json') for s in SEEDS]
            assert all(q['order']==[k+1 for k in orders[j]] and q['seed']==s and q['method']==method for q,s in zip(rows,SEEDS))
            assert not any(q['archive_match'] is False for q in rows)
            expected='archive' if j==0 and decision['source']=='archived' else 'new'
            assert all(q['source']==expected for q in rows)
            sources[name][method]=rows
            res['precision'][name]=expected
    for kind in ['legacy','case']:
        combined={};report={};perms={}
        for pos,name in enumerate(names):
            order=orders[pos];metrics={};sites={}
            for m in panel.names:
                def get(t,k):
                    return score([d['stages'][t][k] for d in sources[name][m]],panel.W[k],kind)
                final=[get(5,k) for k in range(6)]
                first=[get(order.index(k),k) for k in range(6)]
                z=endpoints(final,first,order)
                z['future_absolute']=np.mean([get(t,order[j]) for j in range(1,6) for t in range(j)],axis=0)
                if res['precision'][name]=='new':
                    start=[score([v[k] for v in starts],panel.W[k],kind) for k in range(6)]
                    group=[[get(t,order[j])-start[order[j]] for t in range(j)] for j in range(1,6)]
                    z['E_FWT']=np.mean([v for g in group for v in g],axis=0)
                    z['FWT']=np.mean([g[-1] for g in group],axis=0)
                    z['equal_domain_E_FWT']=np.mean([np.mean(g,axis=0) for g in group],axis=0)
                metrics[m]=z
                sites[m]=np.array([a[0] for a in final])
            combined[name]=metrics
            report[name]=combine(panel,metrics,sites)
        groups=[('matched',names if decision['source']=='fresh' else names[1:])]
        if decision['source']=='archived':groups.append(('including_archives',names))
        for label,nms in groups:
            out={}
            for metric in (k for k in combined[nms[0]]['sgd'] if all(k in combined[n]['sgd'] for n in nms)):
                arm={m:np.stack([combined[n][m][metric] for n in nms]) for m in panel.names}
                mean=panel.report({m:a.mean(0) for m,a in arm.items()})
                extent=panel.report({m:a.max(0)-a.min(0) for m,a in arm.items()})
                extent.pop('ranking')
                mean['paired_range_over_orders']=extent
                mean['differences_by_order']={m:{nms[j]+'-'+nms[i]:panel.interval(a[j]-a[i],True) for i,j in itertools.combinations(range(len(nms)),2)} for m,a in arm.items()}
                out[metric]=mean
            perms[label]=out
        res['channels'][kind]=dict(by_order=report,overall=perms)
    save('summary/ordering.json',res)

if __name__=='__main__':
    fn=os.environ['SECTION']
    if fn=='medical':medical()
    elif fn=='ordering':ordering()
    else:raise ValueError(fn)
    print('PASS',fn)
