"""The final test is enabled only after locking the primary route on validation."""
import os,time,json
from pathlib import Path
import numpy as np
from loader import build,methods,checkpoint_dir,features,data,scores,out
from compact import both,byte_counts
from metrics import distances,evaluate,summary
from inference import benchmark_latency,direct_checks

def test_locked(idx,seed):
    decision=json.loads((out/'decision.json').read_text())
    assert decision['locked'] and decision['metric']=='cosine'
    primary=decision['primary']
    names=('fixed','compact','input')
    assert primary in ('fixed','compact')
    m=methods[idx]
    p=checkpoint_dir(m,seed)
    reference=json.loads((Path(os.environ['ORIGINAL'])/f'r{idx}_{seed}.json').read_text())
    assert reference['method']==m and reference['seed']==seed
    first=build(m,p,0)
    memory=byte_counts(first,m)
    stats={s:([],0,0) for s in names}
    rows=[]; checks=[]; limits=[]; case_count=0
    route=primary+'_cosine'
    held=[data(k,'test') for k in range(4)]
    counts=[len(x[2]) for x in held]
    assert counts==[10,4,7,30]
    # All candidate descriptors are stationary, so each evaluation image
    # can be encoded once. For unseen tasks they only enter offline OOD scores.
    Z=[dict(fixed=features(first,m,v),**both(first,m,v)) for v in held]
    for t in range(4):
        net=build(m,p,t) if t else first
        batch=data.__wrapped__(t,'train')
        X=dict(fixed=features(first,m,batch),**both(first,m,batch))
        assert len(X['fixed'])==[25,7,17,45][t]
        del batch
        dist={}
        for name in names:
            score,stats[name]=distances(X[name],[z[name] for z in Z],stats[name])
            assert len(stats[name][0])==t+1
            for metric,S in score.items():
                dist[name+'_'+metric]=S
        # Independent image-to-mask pass with the selected route on all seen cases.
        # Neither the case's oracle head nor its reference score is used to choose the head.
        direct,n=direct_checks(net,first,m,held[:t+1],primary,stats[primary][0],dist[route].argmin(1))
        case_count+=n
        old=reference['stages'][t]
        fg=[]
        for k in range(t+1):
            vector,old_scale=scores(net,m,k,held[k])
            fg.append(vector)
            limits.extend([abs(old_scale-old['reference'][k]),abs(vector.mean()-old['oracle']['dice'][k])])
        row=evaluate(t,dist,counts,fg)
        checks.extend([abs(v-w) for v,w in zip(row[route]['dice'],direct)])
        assert max(limits)<=.001 and max(checks)<=.001,(idx,seed,t,max(checks),max(limits))
        row.update(stage=t+1,direct_dice=direct)
        rows.append(row)
        print('verified',idx,seed,t+1,max(checks),max(limits),time.time(),flush=True)
        if t==3:
            latency=benchmark_latency(net,first,m,{name:s[0] for name,s in stats.items()},
                                      [data(j,'val') for j in range(4)],seed)
        del net
    assert case_count==96
    return dict(method=m,seed=seed,stages=rows,summary=summary(rows,['oracle',*dist]),
                memory=memory,latency=latency,direct=dict(primary=route,scored_cases=case_count,
                max_reference_error=float(max(limits)),max_score_error=float(max(checks))))
