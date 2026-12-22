from selection import *
def load_model(net,slot):
    params=torch.load(P('weights')/(slot+'.pt'),map_location='cpu',weights_only=True)
    net.load_state_dict(params,strict=True)
    finite(net)
def score_seed(seed,choices):
    net=prepare_net(seed)
    references=evaluation_data('plain','test',seed=seed)
    runner=Slice(net,references[0][0])
    counts=[]
    for k in range(1,6):
        load_model(net,'ref_%02d_%d'%(seed,k+1))
        counts.extend(measure(net,[references[k]],'slice',runner))
    refs=means(counts)
    save('private/ref_%d.test.json'%seed,counts)
    save('results/ref_%d.test.json'%seed,dict(seed=seed,reference=refs))
    del net,runner,references
    assert min(refs)>0
    for key,cfg in choices.items():
        net=prepare_net(seed)
        sets=evaluation_data(key,'test',seed=seed)
        runner=Slice(net,sets[0][0])
        initial=measure(net,sets,'slice',runner)
        raw=[]
        for k in domains:
            load_model(net,name(key,seed,cfg,k))
            raw.append(measure(net,sets,'slice',runner))
        save('private/%s_%d.test.json'%(key,seed),dict(initial=initial,stages=raw))
        result=calculate(raw)
        z=np.array(result['matrix']);zero=np.array(means(initial))
        assert len(raw)==6 and z.shape==(6,6)
        result.update(method=key,seed=seed,config=cfg,initial=zero.tolist(),reference=refs,
                      RMA=float(np.mean(z.diagonal()[1:]/refs)),
                      E_FWT=float(np.mean((z-zero)[np.triu_indices(6,1)])))
        save('results/%s_%d.test.json'%(key,seed),result)
        log(scored=key,seed=seed,cases=31)
        del net,runner,sets
        gc.collect();torch.cuda.empty_cache()
def main():
    init()
    locked=read('state/locked.json')
    assert P('state/formal.done').exists() and locked['finalized'] and locked['seeds']==list(range(1,6))
    for seed in locked['seeds']:
        score_seed(seed,locked['selected'])
    save_complete('evaluation',seeds=5,methods=methods)
if __name__=='__main__':main()
