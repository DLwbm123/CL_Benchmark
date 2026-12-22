"""Test-only evaluation of the second protocol with unchanged seeds, inputs, and references."""
from study import *
def main():
    init()
    torch.cuda.set_per_process_memory_fraction(.18)
    lock=read('state/locked.json')
    assert lock['finalized'] and P('state/finalfit.done').exists()
    assert (first_run/'state/evaluation.done').exists()
    for seed in lock['seeds']:
        ref=read(first_run/('results/ref_%d.test.json'%seed))['reference']
        assert len(ref)==5 and min(ref)>0
        for key,cfg in lock['selected'].items():
            model=prepare_net(seed)
            test=evaluation_data(key,'test',seed=seed)
            runner=Slice(model,test[0][0])
            initial=measure(model,test,'slice',runner)
            cases=[]
            for k in domains:
                f=start_1(key,seed)[0] if not k else P('weights')/(name(key,seed,cfg,k)+'.pt')
                model.load_state_dict(torch.load(f,map_location='cpu',weights_only=True),strict=True)
                finite(model)
                cases.append(measure(model,test,'slice',runner))
            save('private/%s_%d.test.json'%(key,seed),dict(initial=initial,stages=cases))
            row=calculate(cases)
            z=np.asarray(row['matrix']);zero=np.asarray(means(initial))
            row.update(method=key,seed=seed,config=cfg,initial=zero.tolist(),reference=ref,
                       E_FWT=float(np.mean((z-zero)[np.triu_indices(6,1)])),
                       RMA=float(np.mean(z.diagonal()[1:]/ref)))
            save('results/%s_%d.test.json'%(key,seed),row)
            log(scored=key,seed=seed)
            del runner,model,test
            gc.collect();torch.cuda.empty_cache()
    save_complete('evaluation',count=5*len(lock['selected']))
if __name__=='__main__':main()
