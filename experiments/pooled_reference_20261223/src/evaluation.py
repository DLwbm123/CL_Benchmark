"""One test pass for each precommitted endpoint after all training is complete."""
from pooled import *
init()
record=P('state/locked.json')
selection=[]
for seed in C['seeds']:
    q=read(done(seed))
    assert q['seed']==seed and q['updates']==42600 and q['epochs']==150
    for mode,ep in [('last',150),('validation',q['selected_epoch'])]:
        assert checkpoint(seed,mode).is_file() and 1<=ep<=150
        selection.append(dict(seed=seed,mode=mode,epoch=ep))
if not record.exists():
    save(record,dict(finalized=True,time=time.time(),protocol=C,entries=selection))
    record.chmod(0o400)
assert read(record)['entries']==selection and read(record)['protocol']==C
tests=dataset('test')
for item in selection:
    seed,mode,epoch=item['seed'],item['mode'],item['epoch']
    out=P('results')/f'{seed}_{mode}.json'
    raw=P('private')/f'test_{seed}_{mode}.json'
    if out.exists() and raw.exists():
        result=read(out)
        assert result['epoch']==epoch and result['mode']==mode and result['seed']==seed
        continue
    net=model(seed)
    load_weight(net,checkpoint(seed,mode),epoch*284)
    v,sites,counts=score(net,tests)
    counters(net,epoch*284)
    if mode=='validation' and epoch==150:assert counts==read(f'private/test_{seed}_last.json')
    save(raw,counts)
    save(out,dict(**item,site_means=sites,A_Dice=v))
    log(scored=seed,mode=mode,epoch=epoch)
    del net
save('state/evaluation.done',dict(time=time.time(),count=len(selection)))
