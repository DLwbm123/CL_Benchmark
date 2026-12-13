"""Seed and ranking sensitivity using only already frozen aggregate matrices."""
from resample import *
import ast,re
from collections import defaultdict
def kendall(a,b):
    v=[np.sign(a[j]-a[i])*np.sign(b[j]-b[i]) for i,j in itertools.combinations(range(len(a)),2)]
    return float(np.mean(v))
def summary(grid):
    names=sorted(grid)
    a=np.array([grid[m] for m in names],float).T
    assert a.shape==(5,len(names)) and np.isfinite(a).all()
    av=a.mean(0)
    # Exhaustive ordered resamples of the five paired training seeds.
    ids=np.array(list(itertools.product(range(5),repeat=5)))
    boot=a[ids].mean(1)
    def first(z):
        winners=abs(z-z.max(1,keepdims=True))<=1.e-12
        return dict(zip(names,(winners/winners.sum(1,keepdims=True)).mean(0).tolist()))
    return dict(arms={k:dist(grid[k]) for k in names},order=[names[j] for j in np.argsort(-av)],
                seed_first=first(a),resampled_seed_first=first(boot),
                tau_seed_mean=float(np.mean([kendall(av,z) for z in a])),
                pairs={names[i]+'-'+names[j]:dict(**change(a[:,i]-a[:,j]),seed_95=quantiles(boot[:,i]-boot[:,j]))
                       for i,j in itertools.combinations(range(len(names)),2)})
def hardcoded(code):
    d={}
    for node in ast.walk(ast.parse(code)):
        if not isinstance(node,ast.Assign):continue
        match=re.fullmatch(r"sgd_results\['([\w-]+)'\]\['(\d+)'\]",ast.unparse(node.targets[0]))
        if match:
            v=ast.literal_eval(node.value)
            d[match.groups()]=np.diag(np.array(v,float))[1:]
    assert len(d)==15
    return d

def main():
    origin=P(os.environ.get('MATRIX_FILE','summary/history_input.json'))
    z=read(origin)
    if os.environ.get('METRIC_CODE'):
        refs=hardcoded(P(os.environ['METRIC_CODE']).read_text())
    else:
        refs={(d,str(i)):np.asarray(s[str(i)]) for d,s in z['code_reference'].items() for i in SEEDS}
    if os.environ.get('EXPORT_AGGREGATES')=='1':
        # Numeric matrices contain task-level averages. Do not copy source or file metadata.
        keep=lambda q:{k:q.get(k) for k in ['method','setting','track','seed','matrix','initial','efwt_logged']}
        fields={k:[keep(q) for q in z[k] if q['track']!='SAM oracle boxes'] for k in ['rma_runs','transfer_runs']}
        fields['independent_references']={d:{str(i):{'matrix':s[str(i)]['matrix']} for i in SEEDS} for d,s in z['independent_references'].items()}
        fields['code_reference']={d:{str(i):refs[d,str(i)].tolist() for i in SEEDS} for d in fields['independent_references']}
        assert len(fields['transfer_runs'])==55
        save('summary/history_input.json',fields)
    assert len(z['rma_runs'])==85
    tracks=defaultdict(list)
    for item in z['rma_runs']:tracks[(item['setting'],item['track'])].append(item)
    out={}
    for (setting,track),items in tracks.items():
        key=setting+'_'+('legacy' if track=='ResUNet legacy' else 'adapted')
        arr=defaultdict(dict)
        ref=np.array([np.diag(z['independent_references'][setting][str(i)]['matrix'])[1:] for i in SEEDS])
        code=np.array([refs[(setting,str(i))] for i in SEEDS])
        assert ref.min()>0 and code.min()>0
        for v in items:
            assert v['seed'] not in arr[v['method']]
            arr[v['method']][v['seed']]=np.diag(v['matrix'])[1:]
        scores={m:np.array([g[i] for i in SEEDS]) for m,g in arr.items()}
        k=ref.shape[1]
        matrix={}
        for label,w in [('standalone',ref),('code_reference',code),('constant_seed_mean',ref.mean(0)),('absolute_skill',np.ones_like(ref)*.01)]:
            matrix[label]=summary({m:(a/w).mean(1) for m,a in scores.items()})
        original=matrix['standalone']
        groups=[summary({m:np.delete(a/ref,i,axis=1).mean(1) for m,a in scores.items()}) for i in range(k)]
        names=sorted(scores)
        means=lambda d:[d['arms'][m]['mean'] for m in names]
        loo={m:dict(low=min(g['arms'][m]['mean'] for g in groups),high=max(g['arms'][m]['mean'] for g in groups),
                    crossings=sum((g['arms'][m]['mean']-1)*(original['arms'][m]['mean']-1)<0 for g in groups)) for m in names}
        matrix['sensitivity']=dict(terms=k,reference_max_absolute_gap_pp=100*abs(ref-code).max(),leave_one=loo,
             rank_changed=sum(g['order']!=original['order'] for g in groups),
             mean_leave_one_tau=float(np.mean([kendall(means(g),means(original)) for g in groups])))
        out[key]=matrix
    fwt={}
    for track in sorted(set(q['track'] for q in z['transfer_runs'])):
        rows=[q for q in z['transfer_runs'] if q['track']==track]
        if len(set(x['method'] for x in rows))<2:continue
        metrics=defaultdict(lambda:defaultdict(dict))
        for v in rows:
            m=v['method'];s=v['seed'];t=np.array(v['matrix'])
            assert t.shape==(6,6)
            i,j=np.triu_indices(6,1)
            raw=t[i,j]
            assert len(raw)==15
            def put(key,x):
                assert s not in metrics[key][m]
                metrics[key][m][s]=float(x)*100
            ef=float(v['efwt_logged']) if v.get('efwt_logged') is not None else float((raw-np.asarray(v['initial'])[j]).mean())
            put('efwt',ef)
            put('absolute',raw.mean())
            put('implied_reference',raw.mean()-ef)
            if v['initial'] is not None:
                base=np.array(v['initial'])
                diff=raw-base[j]
                assert abs(diff.mean()-ef)<1.1e-6
                put('next_only',diff[i+1==j].mean())
                put('equal_domain',np.mean([diff[j==x].mean() for x in range(1,6)]))
                put('without_last',diff[j<5].mean())
        values={k:summary({m:[r[i] for i in SEEDS] for m,r in methods.items()}) for k,methods in metrics.items()}
        fwt[track]=values
    save('summary/sensitivity.json',dict(rma=out,fwt=fwt,seed_draws=5**5))
    print('RMA tracks',len(out),'FWT tracks',len(fwt))
if __name__=='__main__':main()
