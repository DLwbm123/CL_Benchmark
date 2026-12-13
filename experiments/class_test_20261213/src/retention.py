"""Verify archive coverage, conditioning and old-class retention on the protected host."""
from core import *
from mapping import PAPER,SHORT
from diagnosis import diag,main as diagnose
from verify import check_row
from collections import Counter

def summarize(rows):
    q=diag(rows)
    return {k:v for k,v in q.items() if k in ('n','means','whole_fg','whole_old','whole_new','old_nonempty',
        'active_overlaps','topline','wcd','whole_old_each','whole_new_each','per_seed','fg_per_seed')}
def collect():
    diagnose()
    hdr=read('state/headers.json')
    spare=read('state/spares.json')
    assert len(spare)==23
    index={(x['method'],x['slot']):x for x in spare if x['group']!='one_image'}
    assert len(index)==22
    # Include the numbered archives and all other folders with stage weights.
    counts=dict(cells=0,whole=0,controller_check=0,native=0,stages=0)
    truth={};n=0;exceptions=[];log_info=[]
    for h in hdr:
        method,slot=h['method'],h['slot']
        if h['group']=='other':
            out=index[method,slot]
            key=out['group']
        else:
            key=h['group']+'_'+str(h['seed'] or 0)
            out=read('summary/'+key+'.json')
        a=read('private/'+key+'.json')
        assert a['method']==method and a['slot']==slot
        assert [row is not None for row in a['stages']]==[v is True for v in h['finite']]
        if h['group']=='other':
            a['seed']=out['seed']=None
        check_row(a,out,counts,truth)
        n+=1
        if a['errors']:exceptions.append(dict(key=key,errors=a['errors']))
        if h['group'] in PAPER:
            good=[q for q in h['logs'] if q['n_epochs']=='150' and q['baseline_size']=='mid' and q['complete']]
            valid=[x for x in good if x['seed']==str(h['seed'])]
            assert valid
            log_info.append(dict(group=h['group'],seed=h['seed'],bn=h['counts'],finite=h['finite'],
                                 complete_count=len(valid),flags=sorted({x['mib'] for x in valid}),
                                 batch=sorted({x['batch_size'] for x in valid}),
                                 multi=sorted({x['multihead'] for x in valid}),
                                 replay=sorted({x['minibatch_size'] for x in valid if x['minibatch_size']})))
    c=Counter(x for h in hdr for x in h['finite'])
    assert counts['stages']==c[True] and len(hdr)==n==173
    assert len(log_info)==80
    a=read('private/one_image.json');b=next(x for x in spare if x['group']=='one_image')
    a['seed']=b['seed']=1
    check_row(a,b,dict(counts),truth)
    parity={k:b[k] for k in ('max_diff','wcd_diff','fg_diff')}
    misc=[]
    for i,out in enumerate(spare):
        if out['group']=='one_image':continue
        head=out['config']
        misc.append(dict(method=out['method'],variant=out['slot'],multihead=out['multihead'],
                         declared_seed=head.get('seed'),mib=head.get('mib'),training_end=head.get('complete'),
                         epochs=head.get('n_epochs'),d=out['d'],errors=out['errors'],**{k:out.get(k) for k in ('old','new','fg','wcd')}))
    retention={}
    for k,q in read('state/diagnosis.json').items():
        if not k.endswith('_unnumbered') and k!='rma' and not k.startswith('native_'):
            assert all(i in range(1,6) for i in q['seeds'])
        keep=('n','means','whole_fg','whole_old','whole_new','old_nonempty','active_overlaps','topline',
              'wcd','whole_old_each','whole_new_each','per_seed','fg_per_seed')
        retention[k]={key:v for key,v in q.items() if key in keep}
    corrected=[]
    for i in range(1,6):
        a=read(f'private/dan_{i}.json')
        a['whole']=a['whole']['matched']
        corrected.append(a)
    retention['dan_matched']=summarize(corrected)
    result=dict(archive=dict(groups=n,found=c[True]+c[False],nonfinite=c[False],unavailable=c[None],
                         verified=counts,exceptions=exceptions),retention=retention,header=log_info,auxiliary=misc,
                projection_parity=parity,selection=read('state/selection.json'))
    save('state/inventory.json',result)
    print('checked',result['archive'],parity,flush=True)
if __name__=='__main__':collect()
