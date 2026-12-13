"""Empirical concordance for fixed protocols. The block resampled here is a whole seed."""
from resample import read, save, change, dist, quantiles, SEEDS
from pathlib import Path
import itertools
import numpy as np

ids=np.array(list(itertools.product(range(5),repeat=5)))
indices=lambda x:list(itertools.combinations(range(len(x)),2))
def signs(rows):
    a=np.asarray(rows)
    diff=np.stack([a[...,j]-a[...,i] for i,j in indices(a.T)],-1)
    return np.where(np.abs(diff)<1e-12,0,np.sign(diff))
def tops(rows,keys):
    eq=np.abs(rows-np.max(rows,axis=-1,keepdims=True))<1e-12
    return dict(zip(keys,np.mean(eq/eq.sum(-1,keepdims=True),axis=0).tolist()))
def by_seed(a,arms):
    assert a.shape==(5,len(arms))
    reference=signs(a.mean(0));loo=(a.sum(0)-a)/4
    boot=a[ids].mean(1)
    tau=signs(a)@reference/len(reference)
    return dict(seed_first=tops(a,arms),paired_seed_resample_first=tops(boot,arms),
                leave_seed_out_first=tops(loo,arms),
                seed_tau_a=tau.tolist(),rank_matches=int(np.all(signs(a)==reference,axis=-1).sum()),
                leave_seed_out_rank_matches=int(np.all(signs(loo)==reference,axis=-1).sum()),
                pairwise={arms[j]+'-'+arms[i]:dict(**change(a[:,j]-a[:,i]),
                          exhaustive_seed_95=quantiles(boot[:,j]-boot[:,i])) for i,j in indices(arms)})
def evaluate(groups,arms):
    # shape [order, seed, method]. Reuse each seed draw in every order.
    names=list(groups)
    a=np.stack([np.column_stack([g['arms'][m]['values'] for m in arms]) for g in groups.values()])
    assert a.shape==(len(names),5,len(arms))
    z=a.mean(1)
    result=dict(order_means=z.tolist(),methods=arms,order_names=names,
                by_order={k:by_seed(v,arms) for k,v in zip(names,a)},averaged=by_seed(a.mean(0),arms))
    if len(names)<2:return result
    ref=signs(z.mean(0))
    # Tau-a uses no correction for ties, all ties contribute zero to the numerator.
    result.update(top_across_orders=tops(z,arms),
                  order_rank_matches=int(np.all(signs(z)==ref,axis=-1).sum()),
                  order_ranges={m:float(np.ptp(z[:,k])) for k,m in enumerate(arms)},
                  order_specific_seed_sd={m:a[:,:,k].std(axis=1,ddof=1).tolist() for k,m in enumerate(arms)})
    result['pairs_of_orders']={}
    for i,j in indices(names):
        pair=names[j]+'-'+names[i]
        specific={}
        for l,r in indices(arms):
            x=a[j,:,r]-a[j,:,l];y=a[i,:,r]-a[i,:,l]
            specific[arms[r]+'-'+arms[l]]=dict(
                means=[float(y.mean()),float(x.mean())],
                flipped=bool(x.mean()*y.mean()<0),seeds_flipped=int((x*y<0).sum()),
                difference_in_differences=change(x-y),seed_95=quantiles((x-y)[ids].mean(1)))
        result['pairs_of_orders'][pair]=dict(
            tau_a_of_means=float(np.mean(signs(z[i])*signs(z[j]))),
            mean_within_seed_tau_a=float(np.mean(signs(a[i])*signs(a[j]))),
            seed_top_match=int((np.argmax(a[i],1)==np.argmax(a[j],1)).sum()),contrasts=specific)
    return result
def main():
    out={'paired_seed_draws':len(ids)}
    medical=read('summary/medical.json')
    out['medical']={k:{metric:evaluate({'locked':row},['ted','cauaug'])
                        for metric,row in channel.items()} for k,channel in medical['channels'].items()}
    if Path('summary/class_readout.json').is_file():
        q=read('summary/class_readout.json')
        assert q['reference_gap_pp']<=.1 and q['seeds']==SEEDS and q['cells']==30
        mat=q['stages']
        assert all([len(row) for row in x]==[1,2,3] for x in mat)
        final=np.array([v[-1] for v in mat])
        diag=np.array([[v[i][i] for i in range(3)] for v in mat])
        b=final[:,:2]-diag[:,:2]
        assert diag.min()>0
        vals={'A':final.mean(1),'initial_skill':diag.mean(1),'BWT':b.mean(1),'BWTR':100*(b/diag[:,:2]).mean(1)}
        out['class_local']={k:dict(**dist(v),seed_95=quantiles(v[ids].mean(1))) for k,v in vals.items()}
    if Path('summary/splits.json').is_file():
        check=read('summary/splits.json')
        assert np.allclose(check['checks']['stable']['test']['A']['values'],out['class_local']['A']['values'])
        out['class_test']={k:evaluate({'test':q},['sgd','er','mib']) for k,q in check['rank_test'].items()}
    if Path('summary/ordering.json').is_file():
        ordering=read('summary/ordering.json')
        keys=['default','reverse','alternate'] if ordering['selection']['source']=='fresh' else ['reverse','alternate']
        out['ordering']={}
        for kind,channel in ordering['channels'].items():
            out['ordering'][kind]={}
            for metric,mean in channel['overall']['matched'].items():
                groups={k:channel['by_order'][k][metric] for k in keys}
                z=evaluate(groups,['sgd','ewc','er'])
                for m,q in z['averaged']['pairwise'].items():
                    assert np.allclose(q['values'],mean['pairs'][m]['values'])
                out['ordering'][kind][metric]=z
    save('summary/stability.json',out)
    print('exhaustive seed draws',len(ids),list(out))
if __name__=='__main__':main()
