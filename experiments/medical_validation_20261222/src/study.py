"""First-case checkpoint selection, untouched validation remainder for configuration selection."""
from training import *
methods=['ted','cauaug']
choices={'A':dict(lr=.0001,lam=.001),'B':dict(lr=.00002,lam=.001)}
def name(key,seed,config,k):
    return '%s_%02d_%s_%d'%(key,seed,'start' if k==0 else config['id'],k+1)

def val_data(key):
    cut=evaluation_data(key,'val')
    pick=[(x[:t[0]],y[:t[0]],t[:1]) for x,y,t in cut]
    hold=[(x[t[0]:],y[t[0]:],[v-t[0] for v in t[1:]]) for x,y,t in cut]
    assert sum(len(t) for _,_,t in hold)==11
    return pick,hold

first_run=e/'20261221_03'
def start_1(key,seed):
    path=first_run/'weights'/('%s_%02d_start_1.pt'%(key,seed))
    previous=first_run/'private'/('%s_%02d_start_1.fit.json'%(key,seed))
    if not path.exists():
        assert seed==23
        path=P('weights')/path.name
        previous=P('private')/previous.name
    return path,previous

def first(net,key,seed,pick,runner):
    f,info=start_1(key,seed)
    if not f.exists():
        assert seed==23
        x,y,_=sample(key,0,'train')
        best=train_stage(net,key,seed,0,None,x,y,pick,runner,None,f.stem,single=True)
    else:
        rec=read(info)
        assert len(rec['trace'])==50 and rec['params']['site']==1
        assert rec['params']['method']==key and rec['params']['seed']==seed
        net.load_state_dict(torch.load(f,weights_only=True,map_location='cpu'),strict=True)
        best=rec['best_epoch']
    finite(net)
    assert int(net.bn1.num_batches_tracked)==best*76
    return best

def run_sequence(key,seed,cfg):
    assert key in methods
    dev=seed in (17,23)
    assert (dev and not P('state/locked.json').exists()) or (seed in range(1,6) and read('state/locked.json')['selected'][key]==cfg)
    tag='%s_%02d_%s'%(key,seed,cfg['id'])
    out=P('results')/(tag+'.json')
    if out.is_file():
        r=read(out)
        assert r['config']==cfg and r['method']==key and r['seed']==seed
        return r
    model=prepare_net(seed)
    assert sum(v.numel() for v in model.parameters())==2915808
    pick,hold=val_data(key)
    runner=Slice(model,pick[0][0])
    a=agent() if key=='cauaug' else None
    bank=None;best_epochs=[];raw=[];steps=0
    for k in domains:
        if k==0:
            best=first(model,key,seed,pick[0],runner)
            if a is not None:
                x,y,_=sample(key,k,'train')
                bank=knowledge(a,x,seed,0)
                del x,y
        else:
            ident=name(key,seed,cfg,k)
            x,y,_=sample(key,k,'train')
            best=train_stage(model,key,seed,k,cfg,x,y,pick[k],runner,bank,ident)
            steps+=read('private/'+ident+'.fit.json')['steps']
            if a is not None and k<5:bank=knowledge(a,x,seed,k)
            del x,y
        best_epochs.append(best)
        if dev:
            row=measure(model,hold,'slice',runner)
            raw.append(row)
            save('private/'+tag+'.val.json',dict(slice=raw))
            log(end=tag,stage=k+1,best=best,slice=means(row))
        else:log(end=tag,stage=k+1,best=best)
    r=dict(method=key,seed=seed,config=cfg,epochs=best_epochs,updates_after_first=steps,development=dev)
    if dev:
        r['slice']=calculate(raw)
        log(finish=tag,final=r['slice']['final'],acquired=r['slice']['acquisition'],BWTR=r['slice']['BWTR'])
    save(out,r)
    return r
def execute(batch):
    init()
    torch.cuda.set_per_process_memory_fraction(.18)
    specs=read('spec/'+batch+'.json')
    for x in specs['runs']:
        gc.collect();torch.cuda.empty_cache()
        run_sequence(x['key'],x['seed'],x['config'])
    save_complete(batch,entries=len(specs['runs']))
