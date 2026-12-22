"""Precompute already triggered development stages without changing the screen or test decision."""
from selection import *
def main():
    init()
    idx=int(os.environ['PREP_NO'])
    spec=read('state/part%d.json'%idx)
    key=spec['key'];seed=spec['seed'];uid=spec['id']
    rs={i:read('results/%s_17_%s.json'%(key,i)) for i in ('A','B')}
    assert all(x['method']==key and x['seed']==17 and x['development'] for x in rs.values())
    cfg=alternate(key,rs)
    if seed==17:
        assert uid=='C' and cfg
    else:
        assert seed==23
        if cfg is not None:rs['C']=read('results/%s_17_C.json'%key)
        ranked,_=rank(rs)
        assert len(ranked)>=2 and uid in ranked[:2] and abs(rs[ranked[0]]['slice']['final']-rs[ranked[1]]['slice']['final'])<3
        cfg={i:rs[uid]['config'][i] for i in ('lr','lam')}
    cfg=dict(id=uid,**cfg)
    assert not P('state/locked.json').exists()
    print('prepared candidate',key,seed,cfg,flush=True)
    def allowed():
        status=read('state/control.json')
        stage=read('state/current.json')
        return status.get('part')=='screen' and status['status']=='running' and any(stage['job'].startswith(p) for p in spec['while']) and (stage['site']<6 or stage['epoch']<=10) and not P('state/locked.json').exists()
    group='phase%d'%idx
    for folder in ['private','weights']:(P(folder)/group).mkdir(exist_ok=True)
    net=prepare_net(seed)
    pick,_=val_data(key);runner=Slice(net,pick[0][0])
    a=agent() if key=='cauaug' else None
    bank=None;published=[]
    for k in range(spec['upto']):
        if not allowed():break
        slot=name(key,seed,cfg,k)
        files=[P('weights')/(slot+'.pt'),P('private')/(slot+'.fit.json')]
        have=all(f.is_file() for f in files)
        if k==0 and seed==17:assert have
        if not have and k>0 and read('state/current.json')['site']>=6:break
        x,y,_=sample(key,k,'train')
        staged=slot if have else group+'/'+slot
        best=train_stage(net,key,seed,k,cfg,x,y,pick[k],runner,bank,staged)
        if not have:
            if not allowed() or any(f.exists() for f in files):break
            for target in files:
                src=target.parent/group/target.name
                os.link(src,target)
                src.unlink()
            published.append(slot)
        if a is not None and k<5:bank=knowledge(a,x,seed,k)
        del x,y
        log(prepared=slot,epoch=best,reuse=have)
    save_complete('part%d'%idx,prepared=published,config=cfg)
if __name__=='__main__':main()
