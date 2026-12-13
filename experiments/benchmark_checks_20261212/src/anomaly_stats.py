"""Summaries over the anomaly-only reconstructions. No patient data in the output."""
from resample import *
p=Panel(['original','matched'],[9])
def class_values(t):
    a=np.asarray([x['cases'] for x in t],float)
    assert a.shape==(5,9,7,3) and (a[:,:,:,2]>0).all()
    z=200*a[:,:,:,0]/(a[:,:,:,1]+a[:,:,:,2])
    assert np.allclose(z.mean((1,2)),[100*x['foreground'] for x in t])
    return {k:p.W[0]@sub.mean(2).T for k,sub in [('foreground',z),('old5',z[:,:,:5]),('new2',z[:,:,5:])]}
def class_read(m,tag):
    rows=[read('private/check_'+m+'_'+tag+'_'+str(i)+'.json') for i in SEEDS]
    assert all(q['method']==m and q['tag']==tag and q['seed']==s for q,s in zip(rows,SEEDS))
    return rows
def generic(rows,key='original'):
    arm=[q[key] for q in rows]
    return dict(legacy=dist([100*x['legacy'] for x in arm]),**{k:p.interval(v) for k,v in class_values(arm).items()})
def paired(left,right):
    a,b=class_values(left),class_values(right)
    return dict(legacy=change([100*(x['legacy']-y['legacy']) for x,y in zip(left,right)]),
                **{k:p.interval(a[k]-b[k],True) for k in a})
def archive():
    cases={}
    for m,tag in [('dan','regular'),('er','regular'),('er','ml'),('sgd','regular'),('joint','regular'),('mib','regular')]:
        cases[m+'_'+tag]=class_read(m,tag)
    assert len(list(P('private').glob('check_lwf_regular*.json')))==1
    valid=read('private/check_lwf_regular_5.json')
    out=dict(B=B,random=RANDOM,per_path={k:generic(v) for k,v in cases.items()},control=read('summary/background.json'),
             lone_finite_legacy=dict(seed=5,legacy=100*valid['original']['legacy'],foreground=100*valid['original']['foreground']))
    both=cases['dan_regular']
    out['per_path']['dan_matched']=generic(both,'matched')
    out['dan_pixel_change']=dist([100*q['changed']/q['total'] for q in both])
    out['dan_matched_minus_original']=paired([v['matched'] for v in both],[v['original'] for v in both])
    out['er_ml_minus_regular']=paired([v['original'] for v in cases['er_ml']],[v['original'] for v in cases['er_regular']])
    save('summary/anomaly.json',out)
def repaired():
    c=generic(class_read('lwf','stable'))
    organ=Panel(['stable'],[10,4,7,30])
    x=[read('private/organ_stable_'+str(i)+'.json') for i in SEEDS]
    out={}
    for kind in ['legacy','case']:
        def get(t,k):
            return score([r['stages'][t][k] for r in x],organ.W[k],kind)
        z=endpoints([get(3,k) for k in range(4)],[get(k,k) for k in range(4)],list(range(4)),allow_zero_draws=True)
        out[kind]={}
        for k,v in z.items():
            if np.isfinite(v).all():
                out[kind][k]=organ.interval(v)
                continue
            assert k=='BWTR' and np.isfinite(v[0]).all()
            bad=~np.isfinite(v[1:])
            out[kind][k]=dict(**dist(v[0]),seed_95=quantiles(organ.seed[1:]@v[0]),
                undefined_patient_draws=int(bad.any(1).sum()),
                undefined_crossed_draws=int((bad & (organ.seed[1:]>0)).any(1).sum()),
                omitted_intervals=['patient_95','crossed_95'])
    results={}
    for s in ['organ','class']:
        states=[read('state/stable_'+s+'_'+str(i)+'.json') for i in SEEDS]
        assert all(q['completed'] and not q['probe'] and q['seed']==i and len(q['stages'])==(2 if s=='class' else 3) for i,q in zip(SEEDS,states))
        stages=[st for q in states for st in q['stages']]
        assert all(z['epochs']==150 and z['warmup']==50 and len(z['loss'])==150 and np.isfinite(z['loss']).all() for z in stages)
        results[s]=dict(stages=len(stages),seconds=sum(r['duration'] for r in stages),updates=sum(r['updates'] for r in stages),peak_mib=max(r['peak'] for r in stages))
    save('summary/repaired.json',dict(B=B,random=RANDOM,heart=c,organ=out,trace=results))
if __name__=='__main__':
    if os.environ['SECTION']=='archive':archive()
    elif os.environ['SECTION']=='repaired':repaired()
    else:raise RuntimeError('unknown')
    print('PASS')
