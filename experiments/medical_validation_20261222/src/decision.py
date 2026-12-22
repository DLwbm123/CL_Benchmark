"""Lock the development result before any test access. No test scores are read here."""
from pathlib import Path as P
import json,time,statistics as st,os
parent=P.cwd().parent/'20261221_03'
def get(p):return json.loads(P(p).read_text())
def summarize(key):
    original=get(parent/'state/locked.json')
    ref17=original['decisions'][key]['seed17'][original['selected'][key]['id']]['slice']
    previous=ref17['final']
    floor=max(70,ref17['acquisition']-5.)
    base='results/%s_23_O.json'%key
    if not P(base).exists():raise ValueError('missing independent development baseline')
    before=get(base)
    assert before['config']==dict(original['selected'][key],id='O',epochs=50)
    prior=before['slice']['final']
    target=st.mean(r['final'] for r in get(parent/'results/unet_validation.json') if r['method']==key)-5
    eligible={};options={}
    for file in sorted(P('results').glob(key+'_17_?.json')):
        r=get(file);z=r['slice'];cfg=r['config'];uid=cfg['id']
        assert r['development'] and r['seed']==17 and r['method']==key and uid not in options
        row=dict(configuration=cfg,final_17=z['final'],acquisition_17=z['acquisition'],updates=r['updates_after_first'],meets_dev_goal=z['final']>=target)
        row['qualifies']=z['final']>=previous+1. and z['acquisition']>=floor
        conf=P('results/%s_23_%s.json'%(key,uid))
        if conf.exists():
            c=get(conf)
            assert c['config']==cfg and c['seed']==23 and c['development'] and c['method']==key
            second=c['slice']
            gain=(z['final']+second['final']-previous-prior)/2
            row.update(final_23=second['final'],acquisition_23=second['acquisition'],mean_delta=gain)
            row['passes']=row['qualifies'] and gain>0 and second['acquisition']>=floor
            if row['passes']:eligible[uid]=row
        options[uid]=row
    assert len(options)<=8
    best=None
    if eligible:
        high=max(v['mean_delta'] for v in eligible.values())
        near=[u for u,v in eligible.items() if high-v['mean_delta']<1.]
        best=max(near,key=lambda u:(eligible[u]['acquisition_17']+eligible[u]['acquisition_23'],-eligible[u]['updates']))
    return dict(previous_17=previous,previous_23=prior,acquisition_minimum=floor,target=target,candidates=options,winner=best)

def main():
    out=P('state/locked.json')
    assert not out.exists()
    details={m:summarize(m) for m in ('ted','cauaug')}
    selected={k:rec['candidates'][rec['winner']]['configuration'] for k,rec in details.items() if rec['winner']}
    assert selected
    report=dict(finalized=True,created=time.time(),selected=selected,decisions=details,seeds=list(range(1,6)))
    with out.open('x') as f:json.dump(report,f,allow_nan=False,indent=2)
    out.chmod(0o400)
    P('state/decision.done').write_text(json.dumps(dict(selected=selected,time=time.time())))
    print('locked',selected,flush=True)
if __name__=='__main__':main()
