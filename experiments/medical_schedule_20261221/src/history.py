from assessment import *
def main():
    init()
    rows=[]
    choice=read(prev/'state/locked.json')
    model=prepare_net(17)
    assert sum(a.numel() for a in model.parameters())==2915808
    runner=None
    for key in ['ted','cauaug']:
        for medical in [True,False]:
            sets=evaluation_data(key,'val',medical,mode='hold')
            if runner is None:runner=Slice(model,sets[0][0])
            for seed in ([41,43] if medical else [1,2,3,4,5]):
                label=key+('_old_' if medical else '_std_')+str(seed)
                outfile=P('private')/(label+'.json')
                if outfile.exists():rec=read(outfile)
                else:rec={'frozen':[],'slice':[]}
                for k in range(len(rec['frozen']),6):
                    if medical:
                        p=source/(key+'_shared50')/(key+'_s%d_stage%d.pt'%(seed,k+1))
                        bundle=torch.load(p,weights_only=True,map_location='cpu')
                        assert bundle['completed_site']==k+1
                        weights=bundle['model']
                    else:
                        weight=('%g'%choice[key]['lambda']) if k else 'shared'
                        p=prev/'weights'/('%s_%d_%s_%d.pt'%(key,seed,weight,k))
                        weights=torch.load(p,weights_only=True,map_location='cpu')
                    model.load_state_dict(weights,strict=True)
                    finite(model)
                    for norm in ['frozen','slice']:
                        rec[norm].append(measure(model,sets,norm,runner if norm=='slice' else None))
                    save(outfile,rec)
                    log(record=label,stage=k+1,peak=peak())
                for norm in rec:
                    out=calculate(rec[norm])
                    rows.append(dict(method=key,seed=seed,schedule='adam' if medical else 'sgd',norm=norm,**out))
                    log(complete=label,mode=norm,acquired=out['acquisition'],final=out['final'])
                save('results/history.json',rows)
    assert len(rows)==28
    save_complete('history',checkpoints=84,patients=11)
if __name__=='__main__':main()
