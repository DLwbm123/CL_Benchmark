"""Fix the choices on validation patients. All candidates have a common stage one."""
import os,time,statistics as st
from core import P,read,save,emit,torch
from search_spec import OPTIONS,FIXED,LEVELS,OTHER,decide,shortlist
from protected_training import run_candidate
from validation_only import validate,folder
def setup():
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.32)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_bf16_supported()
    assert read('state/protection_checks.json')['guard']
    assert read('state/train_finished.json')['positions']==25
    d=P('variants');d.mkdir(mode=0o700,exist_ok=True)
    assert not d.is_symlink() and d.resolve().parent==P.cwd()
    emit(device=torch.cuda.get_device_name(0),scope='train_and_val')
def run():
    setup()
    start=float(P('state/start').read_text())
    stop=start+22*3600
    used={};scores={};completed=set(FIXED);budget=[]
    def record(key,i,include_val):
        if key!='F' and (key,i) not in used:
            if not (folder(key,i)/'done.json').exists():
                assert time.time()+1200<stop,'time reserve'
                assert len(used)<41
            out=run_candidate(key,i,len(used)+1)
            used[key,i]=out
        if include_val and (key,i) not in scores:
            if i>=4:assert P('state/selection_lock.json').exists()
            r=validate(key,i)
            scores[key,i]=r
            emit(validation=key,seed=i,local=r['A'],new=r['d33'],labeled_fg=r['fg'])
            save('state/validation_scores.json',list(scores.values()))
    for i in (1,2,3):record('F',i,True)
    # These three contrasts are unconditional, including seeds 4 and 5.
    for i in range(1,6):
        for key in ('A','O','E'):record(key,i,i<=3)
    def plan_group(keys,reserve):
        q=P('state')/('allow_'+keys[0]+'.json')
        if not q.exists():
            durations=[x['seconds'] for x in used.values()]
            seconds=max(1250,1.12*st.median(durations[-9:]))
            remaining=stop-time.time()
            needed=(2*len(keys)+2+reserve)*seconds+1800
            save(q,dict(keys=list(keys),available=remaining,estimated=needed,run=remaining>needed))
        decision=read(q)
        budget.append(decision)
        emit(screen_group=decision)
        if not decision['run']:return
        for i in (1,2):
            for key in keys:record(key,i,True)
        selected=shortlist(scores,keys)
        for key in selected:record(key,3,True)
        completed.update(keys)
    plan_group(LEVELS,2)
    plan_group(OTHER,4)
    chosen=decide(scores,completed)
    target=P('state/selection_lock.json')
    assert all(seed<=3 for key,seed in scores)
    if target.exists():
        lock=read(target)
        assert lock['decision']==chosen and lock['evidence']==list(scores.values())
    else:
        lock=dict(time=time.time(),decision=chosen,evidence=list(scores.values()),budget=budget)
        save(target,lock)
    emit(locked=chosen['final'],threshold=chosen['threshold'],best=chosen['best'])
    for seed in (4,5):
        for key in chosen['final']:record(key,seed,True)
    assert all((k,i) in scores for k in chosen['final'] for i in range(1,6))
    assert len(used)<=41
    records=[]
    for (key,i),meta in used.items():
        stages=[]
        for t in (2,3):
            z=read(folder(key,i)/f't{t}.json')
            assert z['iterations']==28200 and z['stage']==t and z['seed']==i and z['setting']==key
            history=z.pop('losses')
            assert len(history)==150
            z['loss_start']=history[0];z['loss_end']=history[-1]
            bases=z.pop('bases')
            z['rank']=[b['rank'] for b in bases]
            z['dimension']=[b['dim'] for b in bases]
            z['coverage']=[b['covered'] for b in bases]
            z['orthogonality']=max(b['orthogonality'] for b in bases)
            stages.append(z)
        records.append(dict(meta=meta,stages=stages))
    report=dict(decision=chosen,trials=records,validation=list(scores.values()),
                groups_run=[z['keys'] for z in budget if z['run']],checks=read('state/protection_checks.json'))
    save('state/search.json',report)
    save('state/search_finished.json',dict(complete=True,trained=len(records),final=chosen['final'],time=time.time()))
    emit(complete=True,trained=len(records))
if __name__=='__main__':run()
