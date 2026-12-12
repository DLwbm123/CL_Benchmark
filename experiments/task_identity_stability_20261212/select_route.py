"""Apply the written rule on seen validation performance alone."""
import json
from pathlib import Path
from aggregate import names,save
def choose():
    valid=json.loads(Path('valid/aggregate.json').read_text())
    compact=json.loads(Path('compact/aggregate.json').read_text())
    for m in names:
        for t in range(4):
            a=valid[m]['oracle']['stages'][t]['a_dice'][0]
            b=compact[m]['oracle']['stages'][t]['a_dice'][0]
            assert abs(a-b)<1e-6
    audit={}
    for key,rows in [('moving',valid),('fixed',valid),('compact',compact),('input',compact)]:
        for metric in ('cosine','mahalanobis'):
            name=key+'_'+metric
            measures=[rows[m][name] for m in names]
            audit[name]=dict(pass_all=all(r['passes'] for r in measures),
                             minimum_macro=min(r['worst_macro'] for r in measures),
                             maximum_gap=max(r['max_gap'] for r in measures))
    candidate=next((key for key in ['compact','fixed'] if audit[key+'_cosine']['pass_all']),None)
    return dict(primary=candidate,metric='cosine',locked=candidate is not None,
                retention='training sufficient statistics only',validation=audit)
if __name__=='__main__':
    decision=choose()
    path=Path('decision.json')
    if path.exists():assert json.loads(path.read_text())==decision
    else:save(path,decision)
    print(json.dumps(decision,indent=2))
