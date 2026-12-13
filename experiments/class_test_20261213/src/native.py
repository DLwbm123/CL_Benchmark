"""Independent replay of the frozen whole-heart foreground protocols. No training code is called."""
from core import *
import importlib.util, traceback
from statistics import mean
def model_factory():
    root=e/'20261201'
    os.environ['BUNDLE_DATA']=str(base/'data')
    os.environ['REFERENCE_CODE']=str(e/'20261026/code')
    sys.path.insert(0,str(root/'vendor'))
    ref=importlib.util.spec_from_file_location('original_model',root/'run.py')
    module=importlib.util.module_from_spec(ref)
    ref.loader.exec_module(module)
    module.ROOT=root
    return module
def jobs():
    r=e/'20261201'
    plan=read(r/'all_seeds.json')
    for lane in plan['lanes'].values():
        for j in lane:
            if j['method'] in ['C1','C2','C3'] and not j.get('test'):
                stem=r/j['output']
                assert stem.name=='s'+str(j['seed'])+'_'+j['method']
                yield dict(name=j['method'],method=j['method'],seed=j['seed'],kind='encoder',path=stem,batch=j['eval_batch'],rank=j['rank'],alpha=j['alpha'])
    root=e/'20261210_class_patient'
    for j in read(root/'jobs.json')['formal']:
        path=root/j['name']
        assert read(path/'scores.private.json')['job']==j
        yield dict(name=j['method']+'_'+j['arm'],method=j['method'],seed=j['seed'],kind='patient',path=path,batch=16)
def heldout():
    with h5py.File(base/'data/MMWHS/whole_heart_test.h5','r') as f:
        ends=(f['patient_info_test'][:].astype(np.int64)+1).tolist()
        x=f['test_images'][...];y=f['test_labels'][...]
    assert ends==list(range(150,1351,150))
    assert x.shape==y.shape==(256,256,1350) and np.isfinite(x).all() and np.isfinite(y).all()
    assert y.min()>=0 and y.max()==7
    return (torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1),dtype=np.float32)).cuda(),
            torch.from_numpy(np.ascontiguousarray(y.transpose(2,0,1),dtype=np.uint8)).cuda(),ends)
@torch.inference_mode()
def whole(net,job,seen,data):
    x,y,ends=data
    batch=job['batch'];native=job['kind']=='encoder'
    net.eval()
    mats=[];flags=[]
    for a,b in zip([0]+ends,ends):
        mat=torch.zeros((8,8),dtype=torch.int64,device='cuda')
        for left in range(a,b,batch):
            right=min(b,left+batch)
            images=x[left:right]
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=native):
                z=net(images) if native else net(images.unsqueeze(1))
            assert z.shape==(right-left,8,256,256)
            flags.append(torch.isfinite(z).all())
            pred=z[:,:seen].argmax(1)
            gt=y[left:right].long()
            gt=torch.where(gt<seen,gt,0)
            mat+=torch.bincount((8*gt+pred).flatten(),minlength=64).reshape(8,8)
        mats.append(mat)
    if not bool(torch.stack(flags).all()):raise FloatingPointError('non-finite output')
    mats=torch.stack(mats).cpu().numpy()
    assert mats.shape==(9,8,8) and (mats.sum((1,2))==150*256**2).all()
    den=mats.sum(1)+mats.sum(2)
    assert (den[:,1:seen]>0).all()
    vals=2*np.diagonal(mats,axis1=1,axis2=2)[:,1:seen]/den[:,1:seen]
    return vals.mean(0).tolist(),mats.tolist()
def run_one(job,data,mod):
    method=job['method'];seed=job['seed'];path=job['path']
    seed_all(seed)
    if job['kind']=='encoder':
        net=mod.Model(method,job['rank'],job['alpha']).cuda()
        previous=read(path/'test.private.json')
        prev=[previous[str(stage)]['classes'] for stage in (1,2,3)]
    else:
        net=SequentialMMWHS.get_backbone(Namespace(model=method,multihead=False,baseline_size='mid')).cuda()
        prev=[np.mean(v,axis=0).tolist() for v in read(path/'scores.private.json')['case_dice']]
    values=[];counts=[]
    for k,seen in enumerate((4,6,8),1):
        if job['kind']=='encoder':
            ckpt=torch.load(path/f's{k:02d}.pt',map_location='cpu',weights_only=True)
            assert ckpt['stage']==k
            mod.restore(net,ckpt['delta'])
        else:
            file=archive/method/f'{seed:03d}'/'T0_latest.pth' if k==1 else path/f'state_{k}.pt'
            sd=torch.load(file,map_location='cpu',weights_only=True)
            validate_sd(sd)
            net.load_state_dict(sd,strict=True)
        vals,mat=whole(net,job,seen,data)
        values.append(vals);counts.append(mat)
    diff=max(abs(a-b) for x,y in zip(prev,values) for a,b in zip(x,y))
    assert list(map(len,values))==list(map(len,prev))==[3,5,7]
    return dict(group='native_'+job['name'],kind=job['kind'],seed=seed,split='test',values=values,previous=prev,max_class_gap_pp=diff*100,cases=counts)
def main():
    init()
    mod=model_factory();data=heldout();items=list(jobs())
    assert len(items)==len({(x['name'],x['seed']) for x in items})==35
    for n,job in enumerate(items,1):
        file=P('private')/('native_'+job['name']+'_'+str(job['seed'])+'.json')
        if file.exists():continue
        try:
            record=run_one(job,data,mod)
            save(file,record)
            record.pop('cases')
            save(P('summary')/file.name,record)
            emit(n=n,total=len(items),group=job['name'],seed=job['seed'],max_gap=record['max_class_gap_pp'],peak_mb=int(torch.cuda.max_memory_reserved()/2**20))
        except Exception as error:
            traceback.print_exc()
            emit(n=n,failed=job['name'],seed=job['seed'],error=type(error).__name__)
            if isinstance(error,torch.cuda.OutOfMemoryError):raise
    emit(complete=True)
if __name__=='__main__':main()
