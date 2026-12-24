"""Precommitted two-seed rule. Independent of the formal evaluation."""
from statistics import mean
KEYS=('ted','cauaug')
DEV=(17,23)
FORMAL=(1,2,3,4,5)
MODES=('frozen','slice')
VARIANTS={'ted':(0,1,2),'cauaug':(0,2)}
def recipe(key,v):
    assert v in VARIANTS[key]
    return dict(method=key,variant=v,scaled=(key=='cauaug' or v>0),
                multiplier=0.1 if v==2 else 1.,weight={'ted':.01,'cauaug':.001}[key])
def prefer(challenger,base):
    delta=[x['final']-y['final'] for x,y in zip(challenger,base)]
    gain=mean(x['acquisition']-y['acquisition'] for x,y in zip(challenger,base))
    assert len(delta)==2
    return min(delta)>0 and mean(delta)>=2.0 and gain>=-3.0
def choose(key,get):
    raw=[get(key,0,s,'frozen') for s in DEV]
    best=raw
    chosen=None
    for v in VARIANTS[key]:
        fixed,per=([get(key,v,s,mode) for s in DEV] for mode in MODES)
        group,mode=(per,'slice') if prefer(per,fixed) else (fixed,'frozen')
        if v==0 or (prefer(group,best) and prefer(group,raw)):
            best=group
            chosen=dict(recipe(key,v),mode=mode)
    return chosen
