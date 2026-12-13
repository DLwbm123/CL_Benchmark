"""Validation selection contract. No model or patient inputs are read in this module."""
from dataclasses import dataclass,asdict
from statistics import mean

@dataclass(frozen=True)
class Option:
    features:int=19
    output:str='none'
    tau:float=.97
    bn_affine:bool=True
    gram:str='centered'
    def public(self):return asdict(self)

FIXED=('E','F','A','O')
LEVELS=('P95','P985','P995')
OTHER=('L','B','R','RB','RBA','RBO')
ORDER=('F','E','A','O')+LEVELS+OTHER
OPTIONS={'F':Option(),'E':Option(10),'A':Option(output='all'),'O':Option(output='old'),
         'P95':Option(tau=.95),'P985':Option(tau=.985),'P995':Option(tau=.995),
         'L':Option(output='freeze_old'),'B':Option(bn_affine=False),
         'R':Option(gram='uncentered'),'RB':Option(gram='uncentered',bn_affine=False),
         'RBA':Option(gram='uncentered',bn_affine=False,output='all'),
         'RBO':Option(gram='uncentered',bn_affine=False,output='old')}
assert set(ORDER)==set(OPTIONS)

def summarize(scores,key,n):
    assert n in (2,3)
    a=[scores[key,i] for i in range(1,n+1)]
    f=[scores['F',i] for i in range(1,n+1)]
    assert all(v['split']=='val' for v in a+f)
    def avg(st,k):return mean(r[k] for r in st)
    out={'setting':key,'n':n}
    for k in ('A','d33','fg'):
        out[k]=avg(a,k)
        out['gap_'+k]=avg(a,k)-avg(f,k)
    out['wins']=sum(x['A']>y['A'] for x,y in zip(a,f))
    out['guard']=out['gap_d33']>=-3 and out['gap_fg']>=-1
    out['eligible']=bool(n==3 and out['guard'] and out['gap_A']>.25 and out['wins']>=2)
    return out

def ordered(scores,keys,n):
    groups=[summarize(scores,key,n) for key in keys]
    return sorted(groups,key=lambda x:(not x['guard'],-x['A'],-x['fg'],ORDER.index(x['setting'])))
def shortlist(scores,keys):
    return [q['setting'] for q in ordered(scores,keys,2)[:2]]
def decide(scores,complete):
    checks={};preferred=[]
    for group in (LEVELS,OTHER):
        if set(group)<=complete:
            checks[group[0]]=ordered(scores,group,2)
            preferred+=shortlist(scores,group)
    candidates=list(FIXED)+preferred
    assert all((k,i) in scores for k in candidates for i in (1,2,3))
    confirm=ordered(scores,candidates,3)
    def winner(pool):
        return next((r['setting'] for r in confirm if r['eligible'] and r['setting'] in pool),'F')
    threshold=winner(LEVELS)
    best=winner(candidates)
    final=list(dict.fromkeys([*FIXED,threshold,best]))
    return dict(screen=checks,confirm=confirm,threshold=threshold,best=best,final=final,
                config={k:OPTIONS[k].public() for k in ORDER},seeds=[1,2,3],selection_split='val')
