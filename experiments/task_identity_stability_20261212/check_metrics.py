"""Independent checks on score conventions and aggregate invariants."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score,roc_curve
from metrics import distances,detect
from aggregate import names,load

def check_calculation():
    rng=np.random.default_rng(4)
    train=[rng.normal(size=(n,12)) for n in (7,8,5)]
    queries=rng.normal(size=(9,12))
    stats=([],0,0)
    for x in train:
        values,stats=distances(x,[queries],stats)
    M=np.stack([x.mean(0) for x in train])
    residual=np.concatenate([x-center for x,center in zip(train,M)])
    cov=np.einsum('ni,nj->ij',residual,residual)/(len(residual)-len(train))
    assert np.isfinite(cov).all() and np.allclose(cov,stats[1]/stats[2])
    shrunk=.9*cov+.1*np.mean(np.diag(cov))*np.eye(12)
    # Use an explicit precision matrix here, unlike the triangular solve in production.
    assert np.allclose(values['mahalanobis'],cdist(queries,M,'mahalanobis',VI=np.linalg.inv(shrunk)))
    assert np.allclose(values['cosine'],cdist(queries,M,'cosine'))
    for scores in (np.arange(9),np.ones(9),np.array([1,2,0,0,1,2,0,3,2]),rng.normal(size=51)):
        truth=np.arange(len(scores))>=4
        actual=detect(scores[~truth],scores[truth])
        fpr,tpr,_=roc_curve(truth,scores,drop_intermediate=False)
        assert abs(actual['auroc']-roc_auc_score(truth,scores))<1e-12
        assert abs(actual['fpr95']-fpr[np.argmax(tpr>=.95)])<1e-12

def check_records():
    previous=Path('../task_identity_20261212')
    if not previous.is_dir():previous=Path('../run_20261212_routing')
    n=0
    for root in [previous,Path('final')]:
        for j,m in enumerate(names):
            for seed in range(1,6):
                run=load(root,j,seed)
                assert run['method']==m
                for t,row in enumerate(run['stages']):
                    for key in run['summary']:
                        if key=='oracle':continue
                        test=row[key]
                        # Correct-route cases can never contribute more than their count.
                        assert np.all(np.asarray(test['dice'])<=np.asarray(test['recall'])+1e-9)
                        cm=np.asarray(test['confusion'])
                        assert abs(np.trace(cm)/cm.sum()-test['accuracy'])<1e-12
                        assert abs((np.diag(cm)/cm.sum(1)).mean()-test['macro'])<1e-12
                        if t<3:
                            by=test['future'];ood=test['ood']
                            assert sum(x['n_ood'] for x in by)==ood['n_ood']
                            auc=sum(x['auroc']*x['n_ood'] for x in by)/ood['n_ood']
                            assert abs(auc-ood['auroc'])<1e-12
                            n+=1
                if m=='dan' and root!=previous:
                    initial=load(previous,j,seed)
                    for a,b in zip(initial['stages'],run['stages']):
                        for distance in ('cosine','mahalanobis'):
                            qa,qb=a[distance],b['fixed_'+distance]
                            assert qa['confusion']==qb['confusion']
                            if 'ood' in qa:assert abs(qa['ood']['auroc']-qb['ood']['auroc'])<1e-9
    return n

if __name__=='__main__':
    check_calculation()
    print('Distance and ROC reference comparisons passed.')
    if Path('final/aggregate.json').exists():
        print('Pooled AUROC decompositions verified:',check_records())
