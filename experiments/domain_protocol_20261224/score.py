"""Recompute S9 and S14A on the locked final checkpoints. No training."""
from stream import *
import subprocess as sp

def paired(values):
    rng=np.random.default_rng(20261212)
    weights=rng.multinomial(5,[.2]*5,20000)/5
    pts=[];boots=[]
    for j in range(6):
        z=np.array([values['cauaug'][i][j]-values['ted'][i][j] for i in range(5)])
        n=z.shape[1]
        a=rng.multinomial(n,[1/n]*n,20000)/n
        boots.append(np.einsum('ij,jk,ik->i',weights,z,a))
        pts.append(z.mean(axis=1))
    delta=np.mean(pts,axis=0)
    return dict(delta=delta.tolist(),mean=float(delta.mean()),sd=float(delta.std(ddof=1)),interval=np.percentile(np.mean(boots,axis=0),[2.5,97.5]).tolist())

def dice(z):
    t,p,g,n=np.asarray(z,dtype=float).T
    assert (p+g-t<=n).all() and (g>0).all() and (np.minimum(p,g)>=t).all()
    return 200*t/(p+g),100*t/(p+g)+100*(n+t-p-g)/(2*n-p-g)
def alt(k):
    with h5py.File(data/'Domain_Prostate'/(NAMES[k]+'.h5'),'r') as h:
        a=h['test_labels'][...]
        assert np.min(np.abs(a-.5))>=.0625
        z=torch.from_numpy(np.ascontiguousarray(np.moveaxis(a>.5,-1,0),dtype=np.uint8))
    return z.cuda()
@torch.no_grad()
def evaluate(k,s,cfg,other):
    expect=read(P('private')/(label(k,cfg['variant'],s)+'.test.json'))['stages']['slice'][-1]
    assert [len(site) for site in expect]==[3,3,8,4,8,5]
    assert cfg['scaled'] and cfg['mode']=='slice'
    net=prepare_net(s)
    sets=evaluation_data(k,'test',medical=cfg['scaled'],seed=s)
    runner=Slice(net,sets[0][0])
    fname,_=saved_model(k,cfg['variant'],s,5)
    net.load_state_dict(torch.load(fname,map_location='cpu',weights_only=True),strict=True)
    assert int(net.bn1.num_batches_tracked)==42750
    # Evaluate only the same foreground prediction with two mask conventions.
    vals=[];patients=[]
    for i,(x,y,ends) in enumerate(sets):
        pred=runner(x)
        a=case_counts(counts_binary(pred,y),ends)
        assert a==expect[i],(k,s,i,'count mismatch')
        b=case_counts(counts_binary(pred,other[i]),ends)
        fg,macro=dice(a)
        patients.append(fg)
        vals.append([fg.mean(),macro.mean(),(dice(b)[0]-fg).mean()])
    stat=np.mean(vals,axis=0)
    assert abs(stat[0]-read(matrix_path(k,s))['values']['slice']['final'])<1e-7
    return stat,patients
def main():
    assert read('state/control.json')['status']=='complete'
    init()
    pid=os.getpid()
    command=sp.check_output(['ps','-ww','-p',str(pid),'-o','args='],text=True).strip()
    print('process',pid,command)
    assert command=='python -B -u -'
    other=[alt(k) for k in domains]
    queried=sp.check_output(['nvidia-smi','-i',os.environ['DEVICE_INDEX'],'--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
    print('device',[(pid,P(row.split(',')[1].strip()).name,row.split(',')[2].strip()) for row in queried.splitlines() if row.startswith(str(pid)+',')])
    scores={};values={}
    for key,cfg in locked().items():
        stats=[];values[key]=[]
        for seed in FORMAL:
            stat,v=evaluate(key,seed,cfg,other)
            stats.append(stat);values[key].append(v)
            gc.collect();torch.cuda.empty_cache()
        scores[key]=dict(average=np.mean(stats,axis=0).tolist(),sd=np.std(stats,axis=0,ddof=1).tolist(),metric_columns=['FG','FG_BG','delta_FG'],verified=31*5)
    scores['paired']=paired(values)
    print('report',json.dumps(scores,allow_nan=False))
if __name__=='__main__':main()
