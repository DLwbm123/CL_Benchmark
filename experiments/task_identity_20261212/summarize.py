"""Validate and pool the 30 aggregate-only runs without pooling patients across seeds."""
import json
from pathlib import Path
import statistics as st
root=Path.cwd()
def aggregate(items):
    return {k:[st.mean(v),st.stdev(v)] if None not in v else None
            for k in items[0] for v in [[row[k] for row in items]]}
groups={}
for idx,m in enumerate(['sgd','ewc_on','er','dan','cit_organ','O2']):
    runs=[json.loads((root/f'r{idx}_{i}.json').read_text()) for i in range(1,6)]
    for seed,x in enumerate(runs,1):
        assert x['seed']==seed and x['method']==m and len(x['stages'])==4
        for t,row in enumerate(x['stages']):
            assert row['stage']==t+1 and row['max_error']<=.001
            for key in ('cosine','mahalanobis'):
                assert [sum(a) for a in row[key]['confusion']]==[10,4,7,30][:t+1]
                assert row[key]['a_dice']<=row['oracle']['a_dice']+1e-12
                if t<3:
                    s=row[key]['ood']
                    assert s['n_id']+s['n_ood']==51
                    assert 0<=s['auroc']<=1 and 0<=s['fpr95']<=1
    groups[m]={k:aggregate([x['summary'][k] for x in runs]) for k in runs[0]['summary']}
    for k in ('cosine','mahalanobis'):
        groups[m][k]['by_stage']=[aggregate([dict(accuracy=s['accuracy'],macro=s['macro'],a_dice=s['a_dice'],
            **{metric:s['ood'][metric] for metric in ('auroc','fpr95') if t<3})
            for x in runs for s in [x['stages'][t][k]]]) for t in range(4)]
    groups[m]['max_error']=max(r['max_error'] for x in runs for r in x['stages'])
(root/'summary.json').write_text(json.dumps(groups,allow_nan=False,indent=2))
