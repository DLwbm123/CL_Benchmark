"""Paired validation with the previous fixed recipe. No test data enter selection."""
from statistics import mean
KEYS=('ted','cauaug')
DEV=(17,23)
FORMAL=(1,2,3,4,5)
def prior(key):
    assert key in KEYS
    return dict(method=key,variant=int(key=='ted'),scaled=True,multiplier=1.,weight=.01 if key=='ted' else .001,mode='slice')
def recipe(key,weighted=True):
    return dict(prior(key),fg=8 if weighted else 1)
def gate(new,old):
    assert len(new)==len(old)==2
    delta=[n['final']-o['final'] for n,o in zip(new,old)]
    acq=[n['acquisition']-o['acquisition'] for n,o in zip(new,old)]
    passed=min(delta)>0 and mean(delta)>=2.0 and mean(acq)>=-3.0
    return dict(delta=delta,gain=mean(delta),acquisition_delta=acq,acquisition_gain=mean(acq),accepted=bool(passed))
