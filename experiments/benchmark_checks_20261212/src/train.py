"""Prospectively ordered six-site runs. This process never opens the test arrays."""
from engine import *
init()
torch.backends.cudnn.deterministic=False
torch.backends.cudnn.allow_tf32=True
assert read('state/qualified.json')['checks_passed']
def train_one(order,method,seed):
    label=f'o{order}_{method}_{seed}'
    done=P('state')/(label+'.json')
    if done.exists():
        assert len(read(done)['stages'])==6
        return
    started=time.time()
    net=prepare_net(seed)
    prior=anchor=None
    mem=Reservoir(seed) if method=='er' else None
    stages=[]
    for t,index in enumerate(ORDERS[order]):
        name=label+f'_t{t+1}'
        out=P('weights')/(name+'.pt')
        record=P('state')/(name+'.json')
        trainer=P('weights')/(label+'_resume.pt')
        s=time.time()
        if out.exists() and record.exists():
            row=read(record);assert row['site']==NAMES[index-1] and row['epoch']==150
            stages.append(row)
            continue
        if t and (len(stages)==t) and not locals().get('ready',False):
            prev=P('weights')/(label+f'_t{t}.pt')
            net.load_state_dict(torch.load(prev,weights_only=True,map_location='cpu'))
            if method!='sgd':
                rec=torch.load(trainer,map_location='cpu',weights_only=True)
                assert rec['stage']==t
                if method=='er':
                    mem.x,mem.y=rec['x'].cuda(),rec['y'].cuda()
                    mem.slots=[0]*32;mem.n=rec['n']
                    mem.rng.set_state(('MT19937',np.asarray(rec['random'],dtype=np.uint32),*rec['rng_tail']))
                else:prior=rec['prior'].cuda();anchor=vector(net.parameters()).detach().clone()
        x,y,ends=load('domain',index-1,'train')
        x,y=tensor_to(x,y)
        shared=(method=='ewc' and t==0)
        if shared:
            basekey=f'o{order}_sgd_{seed}_t1'
            ref=read('state/'+basekey+'.json')
            assert ref['seed']==seed and ref['site']==NAMES[index-1]
            net.load_state_dict(torch.load('weights/'+basekey+'.pt',map_location='cpu',weights_only=True),strict=True)
            stats=ref['loss']
        else:
            stats=fit(net,x,y,seed,index-1,objective(net,prior,anchor),mem=mem,
                      context=name,trace='state/order_progress_tail.json' if key=='tail' else 'state/order_progress.json')
        if method=='ewc':
            prior,anchor=fisher(net,x,y,seed,index-1,prior)
            aux=dict(prior=prior.cpu(),stage=t+1)
            save_torch(trainer,aux)
        if method=='er':
            rng=mem.rng.get_state()
            aux=dict(x=mem.x.cpu(),y=mem.y.cpu(),n=mem.n,random=rng[1].tolist(),rng_tail=list(rng[2:]),stage=t+1)
            save_torch(trainer,aux)
        finite(net)
        expected=sum(150*math.ceil([301,168,345,166,582,704][j-1]/8) for j in ORDERS[order][:t+1])
        if method=='ewc':expected+=sum([301,168,345,166,582,704][j-1] for j in ORDERS[order][:t+1])
        assert int(net.bn1.num_batches_tracked)==expected
        if method=='er':assert mem.n==150*sum([301,168,345,166,582,704][j-1] for j in ORDERS[order][:t+1])
        save_torch(out,net.state_dict())
        entry=dict(method=method,seed=seed,position=t+1,site=NAMES[index-1],slices=len(x),patients=len(ends),
                   epoch=len(stats),loss=stats,updates=150*math.ceil(len(x)/8),shared_first=shared,
                   bn=expected,duration=time.time()-s,peak=peak())
        save(record,entry);stages.append(entry)
        log(finished=name,site=entry['site'],elapsed=entry['duration'])
        ready=True
        del x,y
        gc.collect()
    assert len(stages)==6 and [z['site'] for z in stages]==[NAMES[i-1] for i in ORDERS[order]]
    assert sum(z['updates'] for z in stages)==42750
    save(done,dict(stages=stages,duration=sum(r['duration'] for r in stages),finished=time.time(),order=ORDERS[order]))
    log(complete=label,duration=time.time()-started,memory=peak())
def block(orders,seeds):
    for seed in seeds:
        for order in orders:
            for method in ['sgd','ewc','er']:train_one(order,method,seed)
key=os.environ['STEP'].split(':')[-1]
if key=='fresh':
    block([1,2],range(1,6))
elif key=='tail':
    # Optional schedule only. After repair, a second worker on the same card
    # can consume the last seed before the original queue reaches it.
    assert read('state/control_06.json')['status']=='complete'
    assert read('state/control_04.json')['status']=='running'
    assert not P('state/o1_sgd_4_t1.json').exists()
    assert not any(P('state').glob('o[12]_*_5_t*.json'))
    block([1,2],[5])
elif key=='default':
    cost=sum(read(f'state/o{j}_{m}_{s}.json')['duration'] for j in [1,2] for m in ['sgd','ewc','er'] for s in range(1,6))
    room=float(os.environ['EXPIRES'])-time.time()
    dest=P('state/source.json')
    if not dest.exists():
        save(dest,dict(source='fresh' if room>cost*.575+1800 else 'archived',duration=cost,available=room,threshold=cost*.575+1800))
    if read(dest)['source']=='fresh':block([0],range(1,6))
else:raise KeyError(key)
log(done=True)
