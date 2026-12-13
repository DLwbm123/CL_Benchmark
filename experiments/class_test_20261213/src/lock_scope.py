"""Record the post-validation change of selection criterion before any additional trials."""
import json,os,time
from pathlib import Path as P
from statistics import mean
from search_spec import FIXED,ORDER,LEVELS,OTHER,decide,summarize
def read(p):return json.loads(P(p).read_text())
def write_once(path,data):
    f=P(path)
    if f.exists():
        assert read(f)==data
        return
    tmp=f.with_suffix('.pending')
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
    assert not f.exists()
    tmp.replace(f)

def preference(rows):
    scores={(z['setting'],z['seed']):z for z in rows}
    assert len(rows)==len(scores)==12
    assert set(scores)=={(k,i) for k in FIXED for i in (1,2,3)}
    for z in rows:
        assert z['split']=='val' and len(z['local'])==3 and z['A']==mean(z['local'])
    comparison=[summarize(scores,k,3) for k in FIXED]
    highest=min(comparison,key=lambda z:(-z['A'],ORDER.index(z['setting'])))
    original=decide(scores,set(FIXED))['best']
    return dict(selection_split='val',seeds=[1,2,3],candidates=list(FIXED),
                criterion='highest mean local A-Dice',amended_after_validation=True,
                original_guard_choice=original,selected=highest['setting'],comparison=comparison,
                skipped=list(LEVELS+OTHER),reason='scope limited to the four fixed comparisons')

def apply():
    os.umask(0o077)
    state=P('state')
    assert not (state/'selection_lock.json').exists() and not (state/'heldout.json').exists()
    assert not any(p.is_dir() and p.name.split('_')[0] in LEVELS+OTHER for p in P('variants').iterdir())
    assert not any((P('variants')/f'{k}_{i}'/'val.json').exists() for k in FIXED for i in (4,5))
    result=preference(read(state/'validation_scores.json'))
    assert result['selected']=='O' and result['original_guard_choice']=='F'
    write_once(state/'preference.json',result)
    for group in (LEVELS,OTHER):
        write_once(state/('allow_'+group[0]+'.json'),dict(keys=list(group),run=False,reason=result['reason']))
    event=state/'preference_time.json'
    if not event.exists():write_once(event,dict(locked=time.time(),validation_count=12))
    print('fixed choices',result['candidates'],'selection',result['selected'],'skipped',len(result['skipped']))
if __name__=='__main__':apply()
