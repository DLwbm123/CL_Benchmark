"""Class-CL split attribution. Compare every predeclared seen-task cell without choosing among logs."""
from resample import *
tracks=['stable','sgd','er','er_ml','mib','rma','joint','dan']
arm=['sgd','er','mib']
panel=Panel(arm,[9])
def source(k,i):
    r=read(f'private/local_{k}_{i}.json')
    assert r['method']==k and r['seed']==i
    return r
def flat(d):return np.hstack([np.array(q) for q in d])
def metric(a):
    return dict(A=a[3:].mean(0),initial_skill=a[[0,2,5]].mean(0),
                BWT=(a[[3,4]]-a[[0,2]]).mean(0),BWTR=(100*(a[[3,4]]-a[[0,2]])/a[[0,2]]).mean(0))
def fold(a):
    a=np.asarray(a).tolist()
    return [a[:1],a[1:3],a[3:]]
def summarize():
    store={};aggregates=[];evidence={};eligible={}
    for m in tracks:
        rows=[source(m,k) for k in SEEDS]
        val=[];test=[];old=[]
        for r in rows:
            values=r['values'];t=np.vstack(sum(values['test'],[]))
            assert t.shape==(6,9) and np.isfinite(t).all()
            test.append(t)
            if m!='stable':
                v=np.vstack(sum(values['val'],[]))
                assert v.shape==(6,2) and np.isfinite(v).all()
                val.append(v.mean(1))
                old.append(flat(r['archived']))
        # For each seed all three task-specific test files use the same ordered patients.
        a=np.array(test)
        mean=a.mean(2)
        store[m]=np.stack([panel.W[0]@a[:,j].T for j in range(6)])
        assert np.allclose(store[m][:,0].T,mean)
        row=dict(test={k:panel.interval(v) for k,v in metric(store[m]).items()})
        if m!='stable':
            v=np.array(val);o=np.array(old)
            assert v.shape==o.shape==(5,6)
            row.update(val={k:dist(x) for k,x in metric(v.T).items()},
                       archived={k:dist(x) for k,x in metric(o.T).items()})
            dval=np.max(abs(v-o),axis=1);dtest=np.max(abs(mean-o),axis=1)
            tag=[('both' if x<=.1 and y<=.1 else 'val' if x<=.1 else 'test' if y<=.1 else 'unresolved') for x,y in zip(dval,dtest)]
            row['check']=dict(max_val_gap=dval.tolist(),max_test_gap=dtest.tolist(),match=tag,
                              val_cells=int((abs(v-o)<=.1).sum()),test_cells=int((abs(mean-o)<=.1).sum()))
            row['paired_test_minus_val']=change(mean[:,3:].mean(1)-v[:,3:].mean(1))
        for s in SEEDS:
            values=dict(test=fold(mean[s-1]))
            if m!='stable':values.update(val=fold(v[s-1]),archived=fold(o[s-1]))
            aggregates.append(dict(seed=s,method=m,matrices=values))
        evidence[m]=row
    assert store['rma'][[2,5]].min()>0
    for m in arm:
        z=metric(store[m])
        z['RMA']=(store[m][[2,5]]/store['rma'][[2,5]]).mean(0)
        eligible[m]=z
    ranking={k:panel.report({m:q[k] for m,q in eligible.items()}) for k in eligible[arm[0]]}
    values=[z['matrices']['test'] for z in aggregates if z['method']=='stable']
    assert len(values)==5
    anchor=read('summary/class_reference.json')
    assert abs(values[-1][0][0]-anchor['test']['loaded'][0][0])<1e-5
    save('summary/class_readout.json',dict(reference_seed=5,reference_gap_pp=anchor['val']['gap'],
         original_test_gap_pp=anchor['test']['gap'],cells=30,sites=[9,9,9],seeds=SEEDS,stages=values))
    out=dict(B=B,random=RANDOM,seeds=SEEDS,sites_test=[9]*3,sites_val=[2]*3,threshold_pp=.1,
             checks=evidence,rows=aggregates,rank_test=ranking)
    save('summary/splits.json',out)
    print('PASS',len(aggregates))
if __name__=='__main__':summarize()
