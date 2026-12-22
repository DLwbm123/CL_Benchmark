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

def train_chain(key,seed,config,dev=True):
    assert key in methods
    if dev:
        assert seed in (17,23) and not P('state/locked.json').exists()
    else:
        assert seed in range(1,6) and read('state/locked.json')['selected'][key]==config
    tag='%s_%02d_%s'%(key,seed,config['id'])
    out=P('results')/(tag+'.json')
    if out.is_file():
        row=read(out)
        assert row['config']==config and row['seed']==seed
        return row
    net=prepare_net(seed)
    assert sum(p.numel() for p in net.parameters())==2915808
    pick,hold=val_data(key)
    runner=Slice(net,pick[0][0])
    archive=agent() if key=='cauaug' else None
    bank=None
    epochs=[];cases=[];fixed=[]
    for k in domains:
        slot=name(key,seed,config,k)
        x,y,_=sample(key,k,'train')
        best=train_stage(net,key,seed,k,config,x,y,pick[k],runner,bank,slot)
        epochs.append(best)
        if k<5 and archive is not None:bank=knowledge(archive,x,seed,k)
        del x,y
        if dev:
            item=measure(net,hold,'slice',runner)
            cases.append(item)
            fixed.append(measure(net,hold,'frozen'))
            save('private/'+tag+'.val.json',dict(slice=cases,frozen=fixed))
            log(end=tag,stage=k+1,best_epoch=best,slice=means(item),frozen=means(fixed[-1]))
        else:log(end=tag,stage=k+1,best_epoch=best)
    row=dict(method=key,seed=seed,config=config,epochs=epochs,updates=STEPS,development=dev)
    if dev:
        row.update(slice=calculate(cases),frozen=calculate(fixed))
        log(finish=tag,final=row['slice']['final'],acquisition=row['slice']['acquisition'],old_drop=row['slice']['old5']-row['slice']['old6'])
    save(out,row)
    return row

def chain(key,seed,letter,cfg):
    gc.collect();torch.cuda.empty_cache()
    return train_chain(key,seed,dict(id=letter,**cfg))

def rank(rs):
    floor=max(65,rs['A']['slice']['acquisition']-5)
    valid=[i for i,v in rs.items() if v['slice']['acquisition']>=floor]
    return sorted(valid,key=lambda i:(-rs[i]['slice']['final'],i)),floor

def alternate(key,rows):
    order,floor=rank(rows)
    if not order:return dict(lr=choices['A']['lr'],lam=.0003)
    winner=rows[order[0]]
    stats=winner['slice']
    if stats['final']<70 or stats['old5']-stats['old6']>8:
        return dict(lr=winner['config']['lr'],lam=.01 if key=='ted' else .003)
    return None

def screen():
    assert P('state/history.done').exists() and P('state/checks.done').exists()
    if P('state/locked.json').exists():
        assert read('state/locked.json')['finalized'];return
    records={k:{} for k in methods}
    for uid in ('A','B'):
        for key in methods:
            records[key][uid]=chain(key,17,uid,choices[uid])
    decisions={};selected={}
    for key in methods:
        rs=records[key]
        more=alternate(key,rs)
        if more:rs['C']=chain(key,17,'C',more)
        order,floor=rank(rs)
        confirm={}
        avgs={k:v['slice']['final'] for k,v in rs.items()}
        if len(order)>1 and avgs[order[0]]-avgs[order[1]]<3:
            for uid in order[:2]:
                cfg=rs[uid]['config'].copy()
                del cfg['id']
                item=chain(key,23,uid,cfg)
                confirm[uid]=item
                avgs[uid]=(avgs[uid]+item['slice']['final'])/2
            order=sorted(order[:2],key=lambda i:(-avgs[i],i))
        hist=[v['final'] for v in read('results/history.json') if (v['method'],v['schedule'],v['norm'])==(key,'sgd','frozen')]
        assert len(hist)==5
        cut=statistics.mean(hist)
        best=order[0] if order else None
        if best is not None and avgs[best]>cut:selected[key]=rs[best]['config']
        decisions[key]=dict(rank=order,floor=floor,cut=cut,eligible=key in selected,seed17=rs,seed23=confirm,final_scores=avgs)
        log(decision=key,ranking=order,scores=avgs,advance=key in selected)
        save('results/selection.json',decisions)
    record('state/locked.json',dict(finalized=True,physical=7,created=time.time(),seeds=list(range(1,6)),selected=selected,decisions=decisions))
    assert len(selected)==len(methods),'inspect nonqualifying validation prior to any formal evaluation'
