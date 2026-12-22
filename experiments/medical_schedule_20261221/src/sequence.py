"""Final training only after a full development decision. No use of test labels for selection."""
from selection import *
def run_ref(seed):
    output=P('results')/('anchor_%d.json'%seed)
    if output.exists():
        assert read(output)['seed']==seed
        return
    pick,_=val_data('plain')
    best=[]
    for k in range(1,6):
        net=prepare_net(seed)
        val=pick[k]
        runner=Slice(net,val[0])
        x,y,_end=sample('plain',k,'train')
        slot='ref_%02d_%d'%(seed,k+1)
        assert int(net.bn1.num_batches_tracked)==0
        best.append(train_stage(net,'plain',seed,k,None,x,y,val,runner,None,slot,single=True))
        del net,runner,x,y
        gc.collect();torch.cuda.empty_cache()
        log(reference=seed,site=k+1,best_epoch=best[-1])
    save(output,dict(seed=seed,epochs=best,sites=[2,3,4,5,6]))

def plan(slots):
    if slots==3:
        # One method on each of the first two lanes. The third lane includes common references.
        return [[(key,seed) for seed in (1,2,3,4)] for key in methods]+[
            [(key,5) for key in methods]+[('plain',seed) for seed in range(1,6)]]
    assert slots==2
    return [[(key,seed) for seed in range(1,6)]+[('plain',seed) for seed in range(1,6) if (seed-1)%2==i] for i,key in enumerate(methods)]

def main():
    init()
    torch.cuda.set_per_process_memory_fraction(.23)
    locked=read('state/locked.json')
    assert locked['finalized'] and list(locked['selected'])==methods
    assert locked['seeds']==list(range(1,6))
    index=int(os.environ['STREAM_NO'])
    count=int(os.environ['STREAM_COUNT'])
    work=plan(count)
    assert sorted(x for lane in work for x in lane)==sorted((k,s) for k in methods+['plain'] for s in range(1,6))
    trained=refs=0
    for key,seed in work[index]:
        gc.collect();torch.cuda.empty_cache()
        if key=='plain':
            run_ref(seed);refs+=5
        else:
            train_chain(key,seed,locked['selected'][key],dev=False)
            trained+=1
        log(trained=key,seed=seed)
    save_complete('stream%d'%index,trained=trained,references=refs)
if __name__=='__main__':main()
