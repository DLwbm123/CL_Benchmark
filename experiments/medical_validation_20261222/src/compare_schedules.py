"""Compare pre-specified runs. Same-seed contrasts are limited to the two Adam ResUNet schedules."""
from aggregate import D,SITES,METHODS,dump,describe,load,st,json,math
def index(rows,method,backbone,seeds):
    block=[v for v in rows if v['method']==method and v['backbone']==backbone]
    assert len(block)==len(seeds) and {int(v['seed']) for v in block}==set(seeds)
    return {int(v['seed']):v for v in block}
def metric(group,measure='A_Dice'):
    values=[float(v[measure]) for v in group.values()]
    assert len(values)==5 and all(math.isfinite(t) for t in values)
    return st.mean(values),st.stdev(values)
def compare():
    prev=load('medical_by_seed.csv')
    old=load('earlier_by_seed.csv')
    latest=load('by_seed.csv')
    pair=[];sizes=[];main=[];sites=[]
    before=load('medical_by_site.csv')
    after=load('by_site.csv')
    locked=json.loads((D/'choices.json').read_text())
    assert locked['finalized'] and locked['seeds']==list(range(1,6))
    for key,method in METHODS.items():
        cfg=locked['selected'][key]
        unet=index(old,method,'U-Net',[41,43,47,53,59])
        standard=index(old,method,'ResUNet',range(1,6))
        base=index(prev,method,'ResUNet',range(1,6))
        new=index(latest,method,'ResUNet',range(1,6))
        u,sd=metric(unet)
        for label,group in [('U-Net',unet),('Shared ResUNet',standard),('50-epoch ResUNet',base),('Selected ResUNet',new)]:
            mean,spread=metric(group)
            main.append(dict(method=method,protocol=label,n=5,mean=mean,sample_sd=spread,unet_minus_method_pp=u-mean,
                             within_5_pp=abs(u-mean)<=5 if label!='U-Net' else None,
                             reaches_unet_minus_5=mean>=u-5 if label!='U-Net' else None,
                             acquisition=metric(group,'acquisition')[0],old_final=metric(group,'old_final')[0],
                             BWTR=metric(group,'BWTR')[0],RMA=metric(group,'RMA')[0],E_FWT=metric(group,'E_FWT')[0]))
        for i in range(1,6):
            a=base[i];b=new[i]
            t=json.loads((D/f'{key}_{i}.test.json').read_text())
            assert t['config']==cfg and abs(float(b['A_Dice'])-t['final'])<1e-8
            pair.append(dict(method=method,seed=i,**{v:float(b[v])-float(a[v]) for v in ['acquisition','old_final','A_Dice','BWTR','RMA','E_FWT']}))
            for site in SITES:
                x,y=[next(row for row in group if row['site']==site and row['method']==method and int(row['seed'])==i) for group in [before,after]]
                assert x['initial']==y['initial'] and x['reference']==y['reference']
                if site==SITES[0]:assert x['acquisition']==y['acquisition']
                sites.append(dict(method=method,seed=i,site=site,previous=float(x['final']),selected=float(y['final']),
                                  delta=float(y['final'])-float(x['final']),acquisition_change=float(y['acquisition'])-float(x['acquisition'])))
        gains=[p['A_Dice'] for p in pair if p['method']==method]
        sizes.append(dict(method=method,selected=cfg['id'],mean_paired_gain=st.mean(gains),sample_sd=st.stdev(gains),
                          positive_seeds=sum(v>0 for v in gains),lowest=min(gains),highest=max(gains),
                          unet_mean=u,unet_sample_sd=sd,required=u-5,selected_mean=metric(new)[0],gap=u-metric(new)[0]))
    dump('protocol_summary.csv',main)
    dump('paired_by_seed.csv',pair)
    dump('paired_summary.csv',describe(pair,['method'],['acquisition','old_final','A_Dice','BWTR','RMA','E_FWT']))
    dump('target.csv',sizes)
    dump('site_comparison.csv',describe(sites,['method','site'],['previous','selected','delta','acquisition_change']))
    print('Verified 10 matched ResUNet comparisons. U-Net seeds are separate.')
if __name__=='__main__':compare()
