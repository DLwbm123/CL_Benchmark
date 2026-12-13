"""One held-out replay per trained arm, after all paired training has stopped."""
from core import *
from paired_train import paths, plan
from diagnosis import diag
from verify import check_row
from analyse import per_seed

def evaluate(seed,branch,payload):
    dest=P('private')/f'paired_{branch}_{seed}.json'
    if dest.exists():return read(dest)
    out=dict(group='paired_'+branch,seed=seed,split='test',stages=[],whole=None,errors={})
    for t in range(3):
        spec=(seed,t,branch if t else 'common')
        root,path,meta=paths(spec)
        assert read(meta)['complete']
        sd=torch.load(path,weights_only=True,map_location='cpu')
        validate_sd(sd)
        net=restore('gpm',t,sd)
        assert sum(q.numel() for q in net.parameters())==2906784
        out['stages'].append([score(net,'gpm',j,payload) for j in range(t+1)])
        if t==2:out['whole']=score(net,'gpm',3,payload)
        del net,sd
    save(dest,out)
    return out
def sensitivity(data):
    # data dimensions are arm x seed x patient x endpoint. Resample seeds
    # and patients once per iteration, keeping both arms and all tasks paired.
    assert data.shape==(2,5,9,4) and np.isfinite(data).all()
    delta=data[1]-data[0]
    rng=np.random.default_rng(20261213)
    seeds=rng.multinomial(5,[.2]*5,size=20000)/5
    cases=rng.multinomial(9,[1/9]*9,size=20000)/9
    dist=(seeds[:,:,None]*cases[:,None,:]).reshape(-1,45)@delta.reshape(45,4)
    out={}
    for j,key in enumerate(['A-Dice','old','new','foreground']):
        d=delta[:,:,j];paired=d.mean(1)
        leave=(d.sum()-d.sum(0))/40
        leave_seed=(d.sum()-d.sum(1))/36
        out[key]=dict(difference=float(d.mean()),sd=float(np.std(paired,ddof=1)),
                      wins=int((paired>0).sum()),ties=int((paired==0).sum()),
                      paired=paired.tolist(),crossed=np.percentile(dist[:,j],[2.5,97.5]).tolist(),
                      leave_seed=[float(leave_seed.min()),float(leave_seed.max())],
                      leave_case=[float(leave.min()),float(leave.max())])
    return out
def train_records():
    out=[]
    for j,spec in enumerate(plan(),1):
        _,f,r=paths(spec)
        z=read(r)
        assert z['complete'] and z['position']==j and z['updates']==28200
        assert (z['seed'],z['stage']-1,z['branch'])==spec and z['bn']==z['stage']*28201
        assert f.is_file() and z['epochs']==len(z['mean_loss'])==150
        losses=np.asarray(z.pop('mean_loss'))
        assert np.isfinite(losses).all()
        z.update(initial_loss=float(losses[0]),last_loss=float(losses[-1]))
        assert len(z['basis'])==(19 if z['stage']<3 else 0)
        out.append(z)
    assert len(out)==25
    return out
def score_pairs():
    assert read('state/train_finished.json')['complete']
    training=train_records()
    init()
    payload=inputs();truth={};outputs={};data=[]
    count=dict(cells=0,whole=0,controller_check=0,native=0,stages=0)
    check_row(read('private/gpm_1.json'),read('summary/gpm_1.json'),dict(count),truth)
    for branch in ['ce','uce']:
        records=[];metrics=[];patients=[]
        for seed in range(1,6):
            r=evaluate(seed,branch,payload)
            assert r['group']=='paired_'+branch and r['seed']==seed
            res=reduced(r)
            patient=check_row(r,res,count,truth)
            v=np.array(r['whole']['cases'])[:,1:]
            fg=200*v[:,:,0]/v[:,:,1:].sum(2)
            split=np.stack([patient,fg[:,:5].mean(1),fg[:,5:].mean(1),fg.mean(1)],axis=1)
            patients.append(split)
            scores=per_seed(res,read(f'summary/rma_{seed}.json'))
            scores.update(old=float(split[:,1].mean()),new=float(split[:,2].mean()))
            assert abs(scores['A-Dice']-patient.mean())<1e-8
            assert abs(scores['foreground']-split[:,3].mean())<1e-8
            if branch=='uce':
                assert abs(res['d'][0][0]-outputs['ce']['runs'][seed-1]['d'][0][0])<1e-8
            metrics.append(dict(seed=seed,d=res['d'],metrics=scores))
            records.append(r)
            emit(branch=branch,seed=seed,metrics=scores)
        data.append(np.array(patients))
        outputs[branch]=dict(runs=metrics,diagnosis=diag(records))
    differences=sensitivity(np.array(data))
    assert count['cells']==60 and count['whole']==10 and count['stages']==30
    result=dict(scores=outputs,paired=differences,checks=count,
                training=training,graph=read('state/device_checks.json'),projection=read('state/projector_checks.json'))
    save('state/pairs.json',result)
    emit(complete=True,delta=differences['A-Dice']['difference'])
if __name__=='__main__':score_pairs()
