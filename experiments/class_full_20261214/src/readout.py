"""Strict final-checkpoint inference, using the locked Class-CL test code."""
import os,time,gc
from core import torch,init,inputs,score,read,save,emit,P,validate_sd
from learn import SEEDS,EPOCHS,STEPS,architecture,check_counter
from endpoints import collect

def evaluate(seed,payload):
    dest=P('private')/f'counts_{seed}.json'
    if dest.is_file():
        row=read(dest)
        assert row['seed']==seed and row['group']=='full' and row['split']=='test'
        return
    meta=read(f'state/trained_{seed}.json')
    snap=torch.load(P('weights')/f'replica_{seed}.pt',map_location='cpu',weights_only=True)
    assert snap['epoch']==meta['epochs']==EPOCHS and snap['seed']==meta['seed']==seed
    assert snap['losses']==meta['losses'] and len(snap['losses'])==EPOCHS
    state=snap['weights'];validate_sd(state)
    net=architecture(seed)
    net.load_state_dict(state,strict=True)
    check_counter(net,EPOCHS*STEPS)
    net=net.cuda().eval()
    local=[score(net,'joint',t,payload) for t in range(3)]
    whole=score(net,'joint',3,payload)
    check_counter(net,EPOCHS*STEPS)
    out=dict(group='full',seed=seed,split='test',local=local,whole=whole)
    save(dest,out)
    emit(evaluated=seed,local=[z['dice'] for z in local],foreground=whole['fg'],WCD=whole['wcd'])

def run():
    done=read('state/train_finished.json')
    assert done['complete'] and done['seeds']==list(SEEDS) and done['steps']==len(SEEDS)*EPOCHS*STEPS
    summaries=[read(f'state/trained_{i}.json') for i in SEEDS]
    assert all(x['complete'] and x['epochs']==EPOCHS and x['steps']==84450 for x in summaries)
    init()
    payload=inputs()
    for i in SEEDS:
        evaluate(i,payload)
        gc.collect()
    del payload
    torch.cuda.empty_cache()
    # Only the five full-supervision models are inferred here. The others supply archived counts.
    reference=os.environ.get('REFERENCE_COUNTS')
    data=collect(P.cwd(),P(reference) if reference else None)
    data.update(cohort=read('state/checked.json'),training=summaries,verification=read('state/numerics.json'))
    save('state/results.json',data)
    save('state/read_finished.json',dict(complete=True,seeds=list(SEEDS),time=time.time()))
    emit(complete=True,checks=data['design'])

if __name__=='__main__':run()
