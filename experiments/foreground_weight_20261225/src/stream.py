"""Use identical supervised updates for the two adaptations; the validation decision is made once."""
from assessment import *
from decision import KEYS,DEV,FORMAL,recipe,gate,prior
import fcntl
from contextlib import contextmanager
from statistics import mean,stdev

BASE=P('state/locked.json')
OLD=e/'20261223_03'
N=(301,168,345,166,582,704)
TOTAL=150*sum(math.ceil(n/8) for n in N)
assert TOTAL==42750
def label(key,v,s):return f'{key}_{v}_{s}'
def validation_path(key,v,s):return P('results')/(label(key,v,s)+'.val.json')
def matrix_path(key,s):return P('results')/(key+'_'+str(s)+'.test.json')
def locked():
    a=read(BASE)
    assert a['finalized'] and sorted(a['choices'])==sorted(KEYS)
    return a['choices']
def saved_model(key,v,s,k):
    assert v==prior(key)['variant'] and k in range(6)
    return P('weights')/(label(key,v,s)+'_'+str(k)+'.pt'),False
def baseline_val(key,s):
    assert s in DEV
    r=read(OLD/validation_path(key,prior(key)['variant'],s))
    cfg=prior(key);cfg.pop('mode')
    assert (r['config'],r['split'],r['seed'],r['updates'])==(cfg,'val',s,TOTAL)
    x=r['values']['slice']
    assert len(x['matrix'])==6
    return x
def on_stage(net,key,s,k):
    # Diagnostic only. Run a separate model so that training BN state is untouched.
    with torch.random.fork_rng(devices=[0]):
        temp=prepare_net(s)
        temp.load_state_dict(net.state_dict())
        data=evaluation_data(key,'val',medical=True,seed=17)
        graph=Slice(temp,data[0][0])
        scores=means(measure(temp,data[:k+1],'slice',graph))
        log(validation_stage=k+1,dice=scores,matched=baseline_val(key,s)['matrix'][k][:k+1])

def fit_sequence(cfg,s):
    key,v=cfg['method'],cfg['variant']
    if s in FORMAL: assert locked()[key]==cfg
    else: assert s in DEV and not BASE.exists()
    assert cfg==recipe(key)
    job=label(key,v,s)
    net=prepare_net(s)
    ag=agent() if key=='cauaug' else None
    bank=None
    for k in range(6):
        f,legacy=saved_model(key,v,s,k)
        if legacy:assert f.is_file(),f.name
        # Build the archive only when it will be needed by a subsequent new stage.
        rebuild=ag is not None and any(not saved_model(key,v,s,h)[0].is_file() for h in range(k+1,6))
        if not f.exists() or rebuild:
            x,y,end=sample(key,k,'train',cfg['scaled'])
            assert len(x)==N[k]
        if f.exists():
            net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True),strict=True)
            finite(net)
        else:
            assert not legacy and (k==0 or ag is None or bank is not None)
            fit_stage(net,key,s,k,x,y,cfg['weight'],bank,job,cfg['multiplier'] if k else 1.)
            save_torch(f,net.state_dict())
        expected=150*sum(math.ceil(n/8) for n in N[:k+1])
        assert int(net.bn1.num_batches_tracked)==expected
        if rebuild: bank=archive(ag,x,s,k)
        if 'x' in locals():del x,y
        log(stage=k+1,model=job,updates=expected,prior=legacy,peak=peak())
        if s in DEV and k in (0,3,4):on_stage(net,key,s,k)

def score(cfg,s,part):
    key,v=cfg['method'],cfg['variant']
    is_test=part=='test'
    if is_test:assert s in FORMAL and locked()[key]==cfg
    else:assert part=='val' and s in DEV and not BASE.exists()
    modes=[cfg['mode']]
    data=evaluation_data(key,part,medical=cfg['scaled'],seed=s if is_test else 17)
    assert sum(len(f[2]) for f in data)==(31 if is_test else 17)
    net=prepare_net(s)
    out={m:[] for m in modes}
    initval={}
    graph=Slice(net,data[0][0]) if 'slice' in modes else None
    for k in range(-1,6):
        if k>=0:
            p,_=saved_model(key,v,s,k)
            net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
            assert int(net.bn1.num_batches_tracked)==150*sum(math.ceil(n/8) for n in N[:k+1])
        for mode in modes:
            rows=measure(net,data,mode,graph if mode=='slice' else None)
            if k<0:initval[mode]=rows
            else:out[mode].append(rows)
    name=label(key,v,s)
    save(P('private')/(name+'.'+part+'.json'),dict(initial=initval,stages=out))
    result={}
    for m in modes:
        a=calculate(out[m])
        a['initial']=means(initval[m])
        a['eligible']=sum(a['matrix'][i][i]>0 for i in range(5))
        if is_test:
            z=np.asarray(a['matrix'])
            a['RMA']=float((z.diagonal()[1:]/REF[s-1]).mean())
            a['E_FWT']=float((z-np.asarray(a['initial']))[np.triu_indices(6,1)].mean())
        result[m]=a
    path=matrix_path(key,s) if is_test else validation_path(key,v,s)
    save(path,dict(config=cfg,split=part,seed=s,updates=TOTAL,values=result))
    log(done=name,split=part,scores={m:(v['final'],v['acquisition']) for m,v in result.items()})
def screen(key,s):
    c=recipe(key)
    f=validation_path(key,c['variant'],s)
    if not f.exists():
        fit_sequence(c,s)
        gc.collect();torch.cuda.empty_cache()
        score(c,s,'val')

def decide():
    states={};choices={}
    for key in KEYS:
        c=recipe(key)
        vals=[];olds=[]
        for s in DEV:
            a=read(validation_path(key,c['variant'],s))
            assert a['config']==c and a['seed']==s and a['split']=='val' and a['updates']==TOTAL
            vals.append(a['values']['slice'])
            olds.append(baseline_val(key,s))
        states[key]=gate(vals,olds)
        choices[key]=recipe(key,states[key]['accepted'])
    if BASE.exists():
        assert locked()==choices and read(BASE)['validation']==states
    else:
        save(BASE,dict(finalized=True,choices=choices,validation=states,dev=list(DEV),at=time.time()))
        BASE.chmod(0o400)
    log(decision=states,choices=choices)

def formal(key,s):
    c=locked()[key]
    assert s in FORMAL and c==recipe(key)
    if matrix_path(key,s).exists():return
    fit_sequence(c,s)
    gc.collect();torch.cuda.empty_cache()
    score(c,s,'test')
def check_ready():
    assert not BASE.exists()
    assert read(OLD/'state/control.json')['status']=='complete'
    assert read(OLD/'state/locked.json')['choices']=={key:prior(key) for key in KEYS}
    assert torch.__version__=='2.7.1+cu128' and torch.backends.cudnn.version()==90701
    assert np.__version__=='1.26.4' and h5py.__version__=='3.16.0'
    for fg in (1,8):
        for case in ('mixed','blank'):
            z=torch.randn(3,2,31,32,device='cuda',requires_grad=True)
            y=(torch.rand((3,31,32),device='cuda')>(.97 if case=='mixed' else 1.)).long()
            w=z.new_tensor([1.,float(fg)])
            p=F.cross_entropy(z,y,weight=w)
            m=1.+(fg-1)*y.float()
            exact=(F.cross_entropy(z,y,reduction='none')*m).sum()/m.sum()
            torch.testing.assert_close(p,exact,rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(torch.autograd.grad(p,z)[0],torch.autograd.grad(exact,z)[0],rtol=1e-5,atol=1e-7)
    checks()
    for key in KEYS:
        for s in DEV:
            base_scores=baseline_val(key,s)
            x=evaluation_data(key,'val',medical=True,seed=17)
            net=prepare_net(s)
            init_scores=means(measure(net,x,'slice',Slice(net,x[0][0])))
            np.testing.assert_allclose(init_scores,base_scores['initial'],rtol=0,atol=1e-4)
            log(verified_seed=s,method=key,baseline=base_scores['final'],init_max_error=float(max(abs(a-b) for a,b in zip(init_scores,base_scores['initial']))))
            del x,net
        gc.collect();torch.cuda.empty_cache()

def summary():
    cfg=locked()
    summary={}
    for key in KEYS:
        c=cfg[key]
        allrows=[];delta=[]
        for s in FORMAL:
            baseline=read(OLD/matrix_path(key,s))
            assert baseline['config']==prior(key) and baseline['seed']==s and baseline['split']=='test'
            if c['fg']==8:
                r=read(matrix_path(key,s))
                assert r['config']==c and r['split']=='test' and r['seed']==s and r['updates']==TOTAL
                a=r['values']['slice']
                source=P('.')
                np.testing.assert_allclose(a['initial'],baseline['values']['slice']['initial'],rtol=0,atol=1e-4)
            else:
                a=baseline['values']['slice'];source=OLD
            raw=read(source/'private'/(label(key,c['variant'],s)+'.test.json'))
            assert calculate(raw['stages']['slice'])['matrix']==a['matrix']
            allrows.append(a)
            delta.append(a['final']-baseline['values']['slice']['final'])
        summary[key]={}
        for f in ('final','acquisition','old6','BWTR','RMA','E_FWT','difference'):
            x=delta if f=='difference' else [r[f] for r in allrows]
            summary[key][f]=dict(mean=mean(x),sd=stdev(x),seeds=x) if all(z is not None for z in x) else dict(mean=None,sd=None,seeds=x)
    save('results/summary.json',dict(choices=cfg,methods=summary))
    log(finished=True)

def main():
    tag=int(os.environ['DRAW_ID'])
    if tag not in (5,16):init()
    if tag==0:check_ready()
    elif 1<=tag<=4:screen(KEYS[(tag-1)%2],DEV[(tag-1)//2])
    elif tag==5:decide()
    elif 6<=tag<16:formal(KEYS[(tag-6)%2],FORMAL[(tag-6)//2])
    else:
        assert tag==16
        summary()
    save(f'state/{tag}.done',dict(time=time.time(),tag=tag))
if __name__=='__main__':main()
