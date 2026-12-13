"""Read the locked protection comparisons once on held-out images. No model selection."""
from core import P,read,save,np,torch,init,emit,seed_all,inputs,score,restore,reduced
from validation_only import frozen
from paired_eval import sensitivity
from verify import check_row
from analyse import per_seed
from search_spec import FIXED
def replay(key,seed,payload):
    source=read(f'private/paired_uce_{seed}.json')
    assert source['group']=='paired_uce' and source['seed']==seed
    if key=='F':return source
    dest=P('private')/f'protect_{key}_{seed}.json'
    if dest.exists():return read(dest)
    # Stage one was trained exactly once and is shared without any new randomization.
    out=dict(group='protect_'+key,seed=seed,split='test',stages=[source['stages'][0]],errors={},whole=None)
    for t in (1,2):
        seed_all(seed)
        net=restore('gpm',t,frozen(key,seed,t))
        assert sum(p.numel() for p in net.parameters())==2906784
        out['stages'].append([score(net,'gpm',j,payload) for j in range(t+1)])
        if t==2:out['whole']=score(net,'gpm',3,payload)
        del net
    save(dest,out)
    return out

def main():
    plan=read('state/selection_lock.json')
    done=read('state/search_finished.json')
    assert done['complete'] and done['time']>=plan['time']
    keys=plan['decision']['final']
    assert list(FIXED)==keys[:4] and keys==done['final'] and 4<=len(keys)<=6
    assert plan['decision']['selection_split']=='val'
    assert plan['decision']==read('state/search.json')['decision']
    init()
    payload=inputs()
    truth={};arrays={};output={}
    count=dict(cells=0,whole=0,controller_check=0,native=0,stages=0)
    for key in keys:
        values=[];cells=[];structures=[];nz=0
        for i in range(1,6):
            row=replay(key,i,payload)
            assert row['group']==('paired_uce' if key=='F' else 'protect_'+key)
            result=reduced(row)
            local=check_row(row,result,count,truth)
            vec=np.array(row['whole']['cases'])[:,1:]
            fg=200*vec[:,:,0]/vec[:,:,1:].sum(2)
            nz+=int((vec[:,:5,0]>0).sum())
            whole=np.stack([local,fg[:,:5].mean(1),fg[:,5:].mean(1),fg.mean(1)],axis=1)
            scores=per_seed(result,read(f'summary/rma_{i}.json'))
            scores.update(old=float(whole[:,1].mean()),new=float(whole[:,2].mean()))
            assert abs(whole[:,0].mean()-scores['A-Dice'])<1e-7 and abs(whole[:,3].mean()-scores['foreground'])<1e-7
            values.append(dict(seed=i,metrics=scores,d=result['d']))
            cells.append(whole)
            structures.append(fg.mean(0))
            emit(setting=key,seed=i,metrics=scores)
        arrays[key]=np.stack(cells)
        output[key]=dict(runs=values,whole_fg=np.mean(structures,axis=0).tolist(),active_overlaps=nz)
    assert count['cells']==30*len(keys) and count['whole']==5*len(keys)
    changes={key+'-F':sensitivity(np.stack((arrays['F'],arrays[key]))) for key in keys if key!='F'}
    changes['O-A']=sensitivity(np.stack((arrays['A'],arrays['O'])))
    save('state/heldout.json',dict(scores=output,paired=changes,checks=count))
    emit(complete=True,settings=keys)
if __name__=='__main__':main()
