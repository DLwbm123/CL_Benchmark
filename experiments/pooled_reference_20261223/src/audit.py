"""Validate raw counts locally. The output contains no patient records."""
from pathlib import Path as P
import statistics as st, time, math, json
def get(f):return json.loads(P(f).read_text())
cfg=get('config.json')
def agree(x,y):
    assert math.isclose(x,y,abs_tol=1e-9,rel_tol=0),(x,y)
def compute(cases,kind):
    n=cfg['patients'][kind]
    assert [len(v) for v in cases]==n
    signature=[];scores=[]
    for group in cases:
        values=[];key=[]
        for tp,p,g,c in group:
            assert all(type(u)==int for u in [tp,p,g,c])
            assert 0<=tp<=min(g,p) and 0<g<=c and p+g-tp<=c and c%65536==0
            values.append(200*tp/(p+g))
            key.append([g,c])
        scores.append(st.mean(values))
        signature.append(key)
    assert [sum(c for g,c in site)//65536 for site in signature]==dict(val=[94,48,75,52,130,192],test=[126,72,158,100,254,320])[kind]
    return scores,signature

def validate(partial=False):
    trains=[];val_signature=None;scored=0
    for i in cfg['seeds']:
        path=f'state/fit_{i}.json'
        if not P(path).exists():
            assert partial
            continue
        a=get(path);q=get(f'private/trace_{i}.json')
        assert a['seed']==i==q['seed'] and a['updates']==42600 and a['epochs']==150
        assert len(q['trace'])==len(q['counts'])==150
        mean_scores=[]
        for k,(step,cases) in enumerate(zip(q['trace'],q['counts']),1):
            assert step['epoch']==k and step['updates']==k*284
            assert step['lr']==(.008 if k<=80 else .004)
            assert 0<=step['loss'] and math.isfinite(step['loss'])
            sites,sig=compute(cases,'val')
            if val_signature is None:val_signature=sig
            assert val_signature==sig
            value=st.mean(sites)
            agree(value,step['validation'])
            mean_scores.append(step['validation'])
        assert a['selected_epoch']==mean_scores.index(max(mean_scores))+1
        agree(a['best_val'],max(mean_scores))
        agree(a['last_val'],mean_scores[-1])
        agree(a['last_loss'],q['trace'][-1]['loss'])
        for tag in ('last','validation'):
            assert P(f'weights/{i}_{tag}.pt').stat().st_size>11000000
        scored+=sum(cfg['patients']['val'])*150
        trains.append(i)
    r=dict(verified_training=trains,validation_patient_scores=scored)
    if partial:return r
    mark=get('state/locked.json')
    assert mark['finalized'] and mark['protocol']==cfg and len(mark['entries'])==10
    assert get('state/evaluation.done')['count']==10
    assert mark['time']>=max(get(f'state/fit_{i}.json')['completed'] for i in cfg['seeds'])
    previous=P('../20261221_03/private/ted_1.test.json')
    test_signature=compute(get(previous)['initial'],'test')[1] if previous.exists() else None
    scanned=set()
    for row in mark['entries']:
        i,m,k=row['seed'],row['mode'],row['epoch']
        assert i in trains and m in ['last','validation'] and (i,m) not in scanned
        assert k==(150 if m=='last' else get(f'state/fit_{i}.json')['selected_epoch'])
        counts=get(f'private/test_{i}_{m}.json')
        if k==150:assert counts==get(f'private/test_{i}_last.json')
        sites,sig=compute(counts,'test')
        if test_signature is None:test_signature=sig
        assert sig==test_signature
        result=get(f'results/{i}_{m}.json')
        assert result['seed']==i and result['mode']==m and result['epoch']==k
        assert len(result['site_means'])==6
        for a,b in zip(sites,result['site_means']):agree(a,b)
        agree(result['A_Dice'],st.mean(sites))
        scanned.add((i,m))
    assert len(scanned)==10
    r.update(test_patient_scores=31*len(scanned),test_sites=6,matched_previous_label_totals=previous.is_file())
    return r
if __name__=='__main__':print(json.dumps(validate()))
