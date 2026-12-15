"""Prospectively ordered six-site runs. This process never opens the test arrays."""
from engine import *
from design import result
assert ORDERS==[list(map(int,t))for t in result[:3]]
ORDERS[:]=[list(map(int,t))for t in result]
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
                      context=name,trace='state/progress.json')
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

# The two existing sequences were fitted by this same optimizer implementation.
reuse=P(os.environ.get('REUSE_PATH',str(e/'20261212_four')))
for order in [1,2]:
    for m in ['sgd','ewc','er']:
        k=f'o{order}_{m}_1'
        doc=read(reuse/'state'/(k+'.json'))
        assert doc['order']==ORDERS[order]and len(doc['stages'])==6
        for j,event in enumerate(doc['stages']):
            assert event['method']==m and event['seed']==1 and event['epoch']==150
            assert event['site']==NAMES[ORDERS[order][j]-1]
            assert (reuse/'weights'/(k+f'_t{j+1}.pt')).is_file()
        assert sum(q['updates']for q in doc['stages'])==42750
todo=[j for j in range(10)if j not in (1,2)]
save('state/schedule.json',dict(orders=ORDERS,fit=todo,reuse=[1,2],seeds=[1],methods=['sgd','ewc','er']))
block(todo,[1])
log(done=True)
