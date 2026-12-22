"""Matched ResUNet implementation for the source-style protocol, with a finite validation screen."""
from assessment import *
from spatial import matrices,apply_geometry
import gc, copy
torch.use_deterministic_algorithms(True)
NTRAIN=(301,168,345,166,582,704)
STEPS=50*sum(math.ceil(v/4) for v in NTRAIN)
assert STEPS==28450
def record(path,value):
    p=P(path)
    assert not p.exists()
    save(p,value)
    p.chmod(0o400)

def supervise(logits,y,fg=1.):
    # The upstream mean two-channel BCE on softmax probabilities equals CE.
    p=logits.softmax(1)
    t=torch.stack([1-y,y],dim=1).float()
    dice=1-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1)
    ce=-(t*logits.log_softmax(1)).sum(1)
    if fg==1.:return dice+ce.mean()
    weights=1+(fg-1)*t[:,1]
    return dice+(ce*weights).sum()/weights.sum()

def knowledge(a,x,seed,k):
    ids=permutation(seed,k,888,len(x))
    pack=((x[torch.as_tensor(ids[j:j+4],device=x.device)],None) for j in range(0,len(ids),4))
    a.domain_knowledge_archive(pack,dict(batch_size=4,input_dim_c=1,input_dim_hw=256),dataset_index=k+1,out_path=None)
    v=[torch.stack(getattr(a,q+'_dataset')) for q in ('magnitude','std','mean')]
    assert all(len(j)==k+1 and torch.isfinite(j).all() for j in v)
    return v

class MedicalStep(Step):
    def __init__(self,net,key,lam,teacher,bank,rate):
        super().__init__(net,None,4)
        self.lr_tensor.fill_(rate)
        self.opt=torch.optim.Adam(self.params,lr=self.lr_tensor,capturable=True,fused=True)
        self.fg=1.
        self.cau=key=='cauaug'
        self.teacher=teacher
        self.lam=lam
        self.bank=bank
        self.bn=[u for u in net.modules() if isinstance(u,nn.BatchNorm2d)]
        assert self.bn
    def scaled_groups(self,ratio):
        # Adam uses the same beta, epsilon and update rule for every trainable parameter.
        # Only the learning rate of the encoder and the bridge is scaled.
        encoder=[];decoder=[]
        for name,p in self.net.named_parameters():
            if not p.requires_grad:continue
            if name.startswith(('conv1.','bn1.','conv2.','residual_conv_1.','residual_conv_2.','bridge.')):encoder.append(p)
            elif name.startswith(('up_residual_conv1.','up_residual_conv2.','up_residual_conv3.','last.')):decoder.append(p)
            else:raise AssertionError(name)
        assert encoder and decoder and len(encoder)+len(decoder)==len(self.params)
        assert 0<ratio<=4
        self.encoder_lr=self.lr_tensor.clone()*ratio
        self.opt=torch.optim.Adam([{'params':encoder,'lr':self.encoder_lr},{'params':decoder,'lr':self.lr_tensor}],
                                  lr=self.lr_tensor,capturable=True,fused=True)
        log(encoder_lr_ratio=ratio,trainable_counts=[sum(p.numel() for p in group) for group in [encoder,decoder]])
    def calculate(self,x,y):
        self.net.zero_grad(set_to_none=True)
        z=forward(self.net,ck(x) if self.cau else x)
        seg=supervise(z,y,self.fg)
        im=sk=tr=seg.new_zeros(())
        if self.teacher is not None:
            with torch.no_grad():
                old=probs(forward(self.teacher,x))
                synthetic=ft(x,self.bank) if self.cau else torch.randn_like(x)
                prev=probs(forward(self.teacher,synthetic))
            for u in self.bn:u.track_running_stats=False
            try:nt=forward(self.net,synthetic)
            finally:
                for u in self.bn:u.track_running_stats=True
            im=kd(z,old,self.cau)
            sk=kd(nt,prev,self.cau)
            if not self.cau:tr=akt(probs(z),old)
        loss=seg+self.lam*(im+sk+tr)
        loss.backward()
        self.opt.step()
        return torch.stack([loss,seg,im,sk,tr]).detach()

def check_adam():
    # Isolate replay and changing LR from stochastic kernels using identical injected gradients.
    p=nn.Parameter(torch.linspace(-1,1,4096,device='cuda'))
    q=nn.Parameter(p.detach().clone())
    p.grad=torch.zeros_like(p);q.grad=torch.zeros_like(q)
    rate=torch.tensor(.0002,device='cuda')
    a=torch.optim.Adam([p],lr=rate,capturable=True,fused=True)
    b=torch.optim.Adam([q],lr=rate,capturable=True,fused=True)
    g=torch.cuda.CUDAGraph()
    for j in range(13):
        rate.fill_(.0002 if j<=7 else .00002*.99**(j-8))
        p.grad.copy_(torch.randn_like(p));q.grad.copy_(p.grad)
        if j==6:
            with torch.cuda.graph(g):a.step()
        if j<6 or j==9:a.step()
        else:g.replay()
        b.step()
        assert int(a.state[p]['step'])==int(b.state[q]['step'])==j+1
        torch.testing.assert_close(p,q,rtol=0,atol=0)
        for field in ('exp_avg','exp_avg_sq'):
            torch.testing.assert_close(a.state[p][field],b.state[q][field],rtol=0,atol=0)
    log(verified='identical Adam parameters and moments',steps=13)

def check_steps():
    check_adam()
    fix(352)
    _,_,A,T=ted_components(paths/'20261109_ted_source/TED_DCMIS')
    ca=agent()
    x=torch.rand((4,1,256,256),device='cuda').contiguous(memory_format=torch.channels_last)
    y=(x[:,0]>.55).long()
    z=torch.randn(4,2,64,64,device='cuda',requires_grad=True)
    p=probs(z);q=probs(torch.randn_like(z));t=y[:,:64,:64]
    u=A(device='cuda:0',gugf=True)(p,q);v=akt(p,q)
    torch.testing.assert_close(u,v,atol=2.e-5,rtol=1.e-5)
    torch.testing.assert_close(torch.autograd.grad(u,z,retain_graph=True)[0],torch.autograd.grad(v,z,retain_graph=True)[0],atol=1.e-7,rtol=1.e-4)
    for obj,width in [(T(),False),(ca,True)]:
        torch.testing.assert_close(obj.multi_class_cross_entropy_no_softmax(p,q),kd(z,q,width),rtol=1.e-5,atol=1.e-5)
    target=F.one_hot(t,2).permute(0,3,1,2).float()
    legacy=1-(2*(p*target).sum()+1)/(p.sum()+target.sum()+1)+F.binary_cross_entropy(p,target)
    torch.testing.assert_close(legacy,supervise(z,t))
    torch.manual_seed(625)
    a=ca.cross_kernel_network(x)
    torch.manual_seed(625)
    torch.testing.assert_close(a,ck(x,lambda *sz:torch.rand(*sz).cuda()),rtol=5e-5,atol=1.e-5)
    bank=knowledge(ca,x,17,0)
    torch.testing.assert_close(ca.fourier_transformer_generator(x),ft(x,bank),rtol=2e-5,atol=1.e-5)
    for key in ['plain','ted','cauaug']:
        net=prepare_net(17).train()
        teacher=None if key=='plain' else copy.deepcopy(net).train().requires_grad_(False)
        step=MedicalStep(net,key,.001,teacher,bank,.0002)
        if key=='plain':
            test=copy.deepcopy(net)
            eager=MedicalStep(test,key,.001,None,None,.0002)
        for j in range(11):
            lr=.0002 if j<8 else .00004
            xx,yy=(x,y) if j!=9 else (x[:2],y[:2])
            step.lr_tensor.fill_(lr)
            value=step(xx,yy).clone()
            if key=='plain':
                eager.lr_tensor.fill_(lr)
                ref=eager.calculate(xx,yy)
                torch.testing.assert_close(value,ref,atol=1.e-6,rtol=1.e-5)
            assert torch.isfinite(value).all()
        if key=='plain':
            for v,w in zip(net.parameters(),test.parameters()):torch.testing.assert_close(v,w,rtol=1e-5,atol=1e-6)
            del test,eager
        assert int(net.bn1.num_batches_tracked)==11
        if teacher is not None:assert int(teacher.bn1.num_batches_tracked)==22
        assert all(float(r['step'])==11 for r in step.opt.state.values())
        finite(net)
        log(passed=key,updates=11,peak=peak(),outputs=value.tolist())
        step.clear()
        del net,teacher,step
        gc.collect();torch.cuda.empty_cache()

def train_stage(net,key,seed,k,config,x,y,pick,runner,bank,slot,single=False):
    epochs=50 if single or k==0 else config['epochs']
    batch=4 if single or k==0 else config.get('batch',4)
    strength=0 if single or k==0 else config.get('spatial',0)
    decay=.99 if single or k==0 else config.get('decay',.99)
    path=P('weights')/(slot+'.pt')
    info=P('private')/(slot+'.fit.json')
    rate=.0002 if single or k==0 else config['lr']
    lam=.0 if single or k==0 else config['lam']
    table=dict(seed=seed,site=k+1,method=key,lr=rate,weight=lam,epochs=epochs)
    if path.exists() and info.exists():
        val=read(info)
        assert val['params']==table and len(val['trace'])==epochs
        net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'),strict=True)
        finite(net)
        return val['best_epoch']
    start=time.time()
    fix(910000+100*seed+k)
    net.train()
    before=int(net.bn1.num_batches_tracked)
    teacher=copy.deepcopy(net).train().requires_grad_(False) if not single and k else None
    step=MedicalStep(net,key,lam,teacher,bank,rate)
    step.size=batch
    ratio=config.get('encoder_rate',1.) if config and k else 1.
    if ratio!=1.:step.scaled_groups(ratio)
    if config and k:step.fg=config.get("foreground",1.)
    valx,valy,ends=pick
    best=-1;ep=0;state=None;trace=[]
    total_steps=0
    assert len(ends)==1 and len(x)==NTRAIN[k]
    for epoch in range(epochs):
        lr=rate*decay**epoch
        step.lr_tensor.fill_(lr)
        if ratio!=1.:step.encoder_lr.fill_(lr*ratio)
        ids=permutation(seed,k,epoch,len(x))
        chunks=[ids[i:i+batch] for i in range(0,len(x),batch)]
        geom=matrices(seed,k,epoch,len(x),strength)
        if geom is not None:geom=geom.to(x.device)
        sums=torch.zeros(5,device='cuda')
        for xb,yb,index in indexed(x,y,chunks):
            if geom is not None:xb,yb=apply_geometry(xb,yb,geom[index])
            sums.add_(step(xb,yb))
        values=(sums/len(chunks)).tolist()
        total_steps+=len(chunks)
        if not all(math.isfinite(v) for v in values):raise FloatingPointError((slot,epoch,values))
        with torch.no_grad():
            pred=runner(valx)
            tp,pr,gt=counts_binary(pred,valy).sum(0).tolist()
            assert gt>0
            score=200*tp/(pr+gt)
            if score>best:
                ep=epoch+1;best=score
                state={k:v.detach().clone() for k,v in net.state_dict().items()}
        trace.append(dict(epoch=epoch+1,lr=lr,encoder_lr=lr*ratio,values=values,selection=score))
        if epochs<=16 or epoch==epochs-1 or epoch in (0,1,4,9,14,19,24,29,34,39,44,49):
            details=dict(job=slot,site=k+1,epoch=epoch+1,steps=total_steps,elapsed=round(time.time()-start,2),score=round(score,4),best_epoch=ep,peak_mib=peak(),loss=values)
            log(**details)
            save('state/current'+os.environ.get('STREAM_NO','')+'.json',dict(details,time=time.time()))
    finite(net)
    assert int(net.bn1.num_batches_tracked)==before+total_steps
    if teacher is not None:assert int(teacher.bn1.num_batches_tracked)==before+2*total_steps
    assert all(float(r['step'])==total_steps for r in step.opt.state.values())
    step.clear()
    net.load_state_dict(state)
    finite(net)
    assert int(net.bn1.num_batches_tracked)==before+ep*math.ceil(len(x)/batch)
    assert abs(means(measure(net,[pick],'slice',runner))[0]-best)<1e-8
    save_torch(path,net.state_dict())
    save(info,dict(params=table,steps=total_steps,best_epoch=ep,best_value=best,trace=trace))
    return ep
