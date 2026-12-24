"""Use identical supervised updates for the two adaptations; the validation decision is made once."""
from assessment import *
from decision import KEYS,DEV,FORMAL,VARIANTS,MODES,recipe,choose
import fcntl
from contextlib import contextmanager
from statistics import mean,stdev

BASE=P('state/locked.json')
OLD=e/'20261220_02'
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
def old_weight(key,s,k):
    lam=recipe(key,0)['weight']
    q=f'{key}_{s}_shared_0.pt' if k==0 else f'{key}_{s}_{lam:g}_{k}.pt'
    return OLD/'weights'/q
def saved_model(key,v,s,k):
    if v==0 and ((s in FORMAL) or (s==17 and k<=2)):
        return old_weight(key,s,k),True
    if k==0:
        scaled=recipe(key,v)['scaled']
        if (key=='cauaug' or not scaled) and s in (*FORMAL,17):
            return old_weight(key,s,0),True
        first=1 if (key=='ted' and scaled) else 0
        name=label(key,first,s)
    else:name=label(key,v,s)
    return P('weights')/(name+'_'+str(k)+'.pt'),False

def fit_sequence(cfg,s):
    key,v=cfg['method'],cfg['variant']
    if s in FORMAL: assert locked()[key]==cfg
    else: assert s in DEV and not BASE.exists()
    assert read(OLD/'state/locked.json')[key]['lambda']==cfg['weight']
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

def score(cfg,s,part):
    key,v=cfg['method'],cfg['variant']
    is_test=part=='test'
    if is_test:assert s in FORMAL and locked()[key]==cfg
    else:assert part=='val' and s in DEV and not BASE.exists()
    modes=[cfg['mode']] if is_test else MODES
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
            if v==0 and m=='frozen':
                ref=read(OLD/'results'/(f"{key}_{s}_{cfg['weight']:g}.json"))
                np.testing.assert_allclose(z,ref['matrix'],rtol=0,atol=1e-4)
        result[m]=a
    path=matrix_path(key,s) if is_test else validation_path(key,v,s)
    save(path,dict(config=cfg,split=part,seed=s,updates=TOTAL,values=result))
    log(done=name,split=part,scores={m:(v['final'],v['acquisition']) for m,v in result.items()})
def development(key,s):
    for v in VARIANTS[key]:
        if validation_path(key,v,s).exists():continue
        gc.collect();torch.cuda.empty_cache()
        cfg=recipe(key,v)
        fit_sequence(cfg,s)
        score(cfg,s,'val')
def select():
    def get(key,v,s,mode):
        row=read(validation_path(key,v,s))
        assert row['config']==recipe(key,v) and row['split']=='val' and row['seed']==s
        return row['values'][mode]
    choices={key:choose(key,get) for key in KEYS}
    if BASE.exists():assert locked()==choices
    else:
        save(BASE,dict(finalized=True,choices=choices,dev=list(DEV),at=time.time()))
        BASE.chmod(0o400)
    log(choices=choices)
def formal(key,s):
    cfg=locked()[key]
    if matrix_path(key,s).exists():return
    fit_sequence(cfg,s)
    score(cfg,s,'test')
def check_ready():
    assert not BASE.exists()
    checks()
    for key in KEYS:
        for seed in FORMAL:
            assert all(old_weight(key,seed,k).exists() for k in domains)
        assert all(old_weight(key,17,k).exists() for k in range(3))
        # Confirm an unchanged three-site path against archived validation scores.
        if key=='cauaug':
            data=evaluation_data(key,'val',medical=True,seed=17)
        else:data=evaluation_data(key,'val',medical=False,seed=17)
        net=prepare_net(17)
        net.load_state_dict(torch.load(old_weight(key,17,2),map_location='cpu',weights_only=True))
        a=means(measure(net,data[:3],'frozen'))
        b=read(OLD/'results'/f"{key}_17_{recipe(key,0)['weight']:g}.json")['matrix'][2]
        np.testing.assert_allclose(a,b,atol=1e-4,rtol=0)
        graph=Slice(net,data[0][0])
        assert measure(net,data[:1],'slice',graph)==measure(net,data[:1],'slice')
        log(validated=key,baseline=a)
        del graph,data,net
def summary():
    cfg=locked()
    allrows={}
    for key in KEYS:
        ms=[]
        for s in FORMAL:
            r=read(matrix_path(key,s));assert r['config']==cfg[key] and r['split']=='test' and r['seed']==s
            a=r['values'][cfg[key]['mode']]
            counts=read(P('private')/(label(key,cfg[key]['variant'],s)+'.test.json'))
            assert calculate(counts['stages'][cfg[key]['mode']])['matrix']==a['matrix']
            ms.append(a)
        allrows[key]={}
        for f in ('final','acquisition','old6','BWTR','RMA','E_FWT'):
            x=[r[f] for r in ms]
            allrows[key][f]=dict(mean=mean(x),sd=stdev(x),seeds=x) if all(z is not None for z in x) else dict(mean=None,sd=None,seeds=x)
    save('results/summary.json',dict(choices=cfg,methods=allrows))
    log(finished=True)
def main():
    tag=int(os.environ['DRAW_ID'])
    if tag not in (5,16):init()
    if tag==0:check_ready()
    elif 1<=tag<=4:development(KEYS[(tag-1)%2],DEV[(tag-1)//2])
    elif tag==5:select()
    elif tag<16:formal(KEYS[(tag-6)%2],FORMAL[(tag-6)//2])
    else:
        assert tag==16
        summary()
    save(f'state/{tag}.done',dict(time=time.time(),tag=tag))
if __name__=='__main__': main()
