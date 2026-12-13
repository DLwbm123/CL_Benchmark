"""Train only. Use the shared controller. Never read the validation or test images here."""
from projector import *
import gc, copy

def load_task(t):
    fname=['myo_lv_la','ra_rv','ao_pa'][t]
    with h5py.File(base/'data'/'MMWHS'/(fname+'.h5'),'r') as f:
        limits=(f['patient_info_train'][:].astype(np.int64)+1).tolist()
        x=f['train_images'][...]
        y=f['train_labels'][...]
    assert x.shape==y.shape==(256,256,1500) and len(limits)==15 and limits[-1]==1500
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.array_equal(np.unique(y),np.arange(LIMITS[t]-OFFSETS[t]))
    x=np.ascontiguousarray(x.transpose((2,0,1)),dtype=np.float32)
    y=np.ascontiguousarray(y.transpose((2,0,1)),dtype=np.uint8)
    y[y>0]+=OFFSETS[t]
    assert int(y.max())==LIMITS[t]-1 and not ((y>0)&(y<=OFFSETS[t])).any()
    return torch.from_numpy(x).unsqueeze(1).cuda(),torch.from_numpy(y).cuda().long()
def order(seed,t,epoch,n=1500):
    return np.random.RandomState(seed*100000+(t+1)*1000+epoch).permutation(n)
def bundle(spec):
    seed,t,branch=spec
    assert (t==0)==(branch=='common')
    return f'{seed}_{t+1}_{branch}'
def predecessor(spec):
    seed,t,branch=spec
    if t:return (seed,t-1,branch if t==2 else 'common')
def plan():
    for seed in range(1,6):
        yield (seed,0,'common')
        for branch in (('uce','ce') if seed%2 else ('ce','uce')):
            for t in (1,2):yield (seed,t,branch)
def paths(spec):
    root=P('weights')/bundle(spec)
    return root,root/'latest.pt',root/'state.json'
def save_tensor(q,x):
    path=q.with_suffix('.part')
    torch.save(x,path)
    path.replace(q)
def load_previous(net,spec):
    previous=predecessor(spec)
    if previous is None:return None
    root,f,z=paths(previous)
    details=read(z)
    assert details['complete'] and details['updates']==28200
    sd=torch.load(f,weights_only=True,map_location='cpu')
    validate_sd(sd)
    net.load_state_dict(sd,strict=True)
    bases=[np.load(root/f'b_{i}.npy',allow_pickle=False) for i in range(19)]
    assert all(a.shape==(m['dim'],m['rank']) for a,m in zip(bases,details['basis']))
    return bases

def extract(net,spec,x,previous):
    seed,t,branch=spec
    root,_,_=paths(spec)
    ids=torch.from_numpy(order(seed,t,999)[:16]).cuda()
    net.train()
    details=[]
    with torch.no_grad():
        net.features(x[ids].contiguous(memory_format=torch.channels_last))
        assert len(net.act)==19
        if t!=2:
            for i,val in enumerate(net.act.values()):
                assert val.shape==(16,net.in_channel[i],net.map[i],net.map[i])
                cov=moment(val)
                basis,stats=update(cov,previous[i] if previous else None,.97+t*.001)
                assert np.isfinite(basis).all()
                with (root/f'b_{i}.part').open('wb') as f:np.save(f,basis,allow_pickle=False)
                (root/f'b_{i}.part').replace(root/f'b_{i}.npy')
                details.append(stats)
                del cov,basis
        net.act.clear()
    return details

class Updater:
    def __init__(self,net,convs,proj,loss):
        self.inputs=(net,list(net.parameters()),convs,proj,loss)
        self.graph=None
        self.warm=0
        self.rate=None
    def run(self,x,y,lr):
        if self.rate!=lr:
            self.clear()
            self.rate=lr
        if len(x)!=8 or self.warm<6:
            self.warm+=1
            return step(*self.inputs,x,y,lr,True)
        if self.graph is None:
            self.x=x.clone();self.y=y.clone()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.objective=step(*self.inputs,self.x,self.y,lr,True)
        else:
            self.x.copy_(x)
            self.y.copy_(y)
        self.graph.replay()
        return self.objective
    def clear(self):
        self.inputs[0].zero_grad(set_to_none=True)
        self.inputs[0].act.clear()
        self.graph=None
        self.x=self.y=self.objective=None
        self.warm=0

def check_device():
    # Check one projected graph update against eager, including a tail batch.
    net,_=new_model(1)
    net=net.to(memory_format=torch.channels_last).train()
    c=filters(net)
    toy=[]
    for w in c:
        dim=w[0].numel()
        # A non-axis-aligned projector protects the first three input directions.
        q=torch.randn(dim,3,device='cuda')
        q=torch.linalg.qr(q,mode='reduced')[0]
        toy.append(q@q.T)
    x=torch.randn((8,1,256,256),device='cuda')
    y=torch.randint(4,6,(8,256,256),device='cuda')
    y[:,100:,:]=0
    updater=Updater(net,c,toy,loss_fn('uce',1))
    for _ in range(6):updater.run(x,y,.008)
    ref=copy.deepcopy(net.state_dict())
    refnet,_=new_model(1)
    refnet=refnet.to(memory_format=torch.channels_last).train()
    refnet.load_state_dict(ref,strict=True)
    rr=[];gg=[]
    for n in [8,8,4]:
        rr.append(step(refnet,list(refnet.parameters()),filters(refnet),toy,loss_fn('uce',1),x[:n],y[:n],.008,True).item())
        gg.append(updater.run(x[:n],y[:n],.008).item())
    assert int(net.bn1.num_batches_tracked)==9
    gap=float(max((a-b).abs().max().item() for a,b in zip(refnet.state_dict().values(),net.state_dict().values())))
    obj=float(np.max(np.abs(np.subtract(rr,gg))))
    assert gap<.0005 and obj<.0005,(gap,obj)
    updater.clear()
    return dict(graph_vs_eager=gap,loss_max_abs=obj,updates=9)

def fit(spec,position):
    root,dest,meta=paths(spec)
    seed,t,branch=spec
    if meta.exists():
        z=read(meta)
        assert z['complete'] and z['updates']==28200 and dest.is_file()
        return
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    assert root.resolve().parent==P('weights').resolve() and not root.is_symlink()
    start=time.time()
    net,args=new_model(seed)
    previous=load_previous(net,spec)
    net=net.to(memory_format=torch.channels_last).train()
    before=int(net.bn1.num_batches_tracked)
    assert before==28201*t
    convs=filters(net)
    proj=matrices(previous)
    x,y=load_task(t)
    assert len(proj)==(19 if t else 0)
    updater=Updater(net,convs,proj,loss_fn(branch,t))
    losses=[]
    emit(started=position,seed=seed,stage=t+1,branch=branch,batches=188)
    for epoch in range(150):
        lr=.008 if epoch<80 else .004
        acc=torch.zeros((),device='cuda')
        ids=torch.from_numpy(order(seed,t,epoch)).cuda()
        for idx in ids.split(8):
            xb=x[idx].contiguous(memory_format=torch.channels_last)
            yb=y[idx]
            acc+=updater.run(xb,yb,lr)
        mean_loss=float(acc)/188.
        if not math.isfinite(mean_loss):raise FloatingPointError((position,epoch,mean_loss))
        losses.append(mean_loss)
        if epoch in (0,1,4,9,79,80) or (epoch+1)%10==0:
            assert int(net.bn1.num_batches_tracked)-before==188*(epoch+1)
            rec=dict(position=position,total=25,seed=seed,stage=t+1,branch=branch,epoch=epoch+1,lr=lr,
                     loss=mean_loss,seconds=time.time()-start,peak_mib=int(torch.cuda.max_memory_reserved()/2**20))
            save('state/training.json',dict(time=time.time(),**rec))
            emit(**rec)
    updater.clear()
    del updater,proj
    assert int(net.bn1.num_batches_tracked)==before+28200
    basis=extract(net,spec,x,previous)
    assert len(basis)==(19 if t<2 else 0)
    assert all(int(mod.num_batches_tracked)==before+28201 for mod in net.modules() if isinstance(mod,torch.nn.BatchNorm2d))
    sd={k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()}
    validate_sd(sd)
    save_tensor(dest,sd)
    secs=time.time()-start
    save(meta,dict(complete=True,position=position,seed=seed,stage=t+1,branch=branch,epochs=150,updates=28200,mean_loss=losses,
                   bn=before+28201,basis=basis,seconds=secs,peak_mib=int(torch.cuda.max_memory_reserved()/2**20)))
    emit(completed=position,total=25,seed=seed,stage=t+1,branch=branch,seconds=secs,energy_ranks=[b['rank'] for b in basis])
    del x,y,net

def train():
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
    assert read('state/projector_checks.json')['loss_reference']
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.32)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    emit(split='train',device=torch.cuda.get_device_name(0),torch=torch.__version__,bf16=torch.cuda.is_bf16_supported())
    assert torch.cuda.is_bf16_supported()
    folder=P('weights')
    folder.mkdir(exist_ok=True,mode=0o700)
    assert not folder.is_symlink() and folder.resolve().parent==P.cwd()
    verify=check_device()
    save('state/device_checks.json',verify)
    emit(checks=verify)
    assert len(list(plan()))==25
    for position,spec in enumerate(plan(),1):
        gc.collect()
        torch.cuda.empty_cache()
        fit(spec,position)
    assert all(read(paths(spec)[2])['complete'] for spec in plan())
    save('state/train_finished.json',dict(complete=True,positions=25,time=time.time()))
    emit(complete=True,positions=25)
if __name__=='__main__':train()
