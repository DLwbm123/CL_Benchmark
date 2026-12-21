"""Two adapters, a shared training budget and a locked validation screen."""
from engine import *
from retention_metrics import retention
from components import cauaug_components,ted_components
import copy
from types import MethodType
from torch import nn
from pathlib import Path
from collections import defaultdict
import statistics
REF=[[66.25253678236903,65.9214237090504,28.545446136876524,46.723103879331944,66.5471541704451],[71.75969994160148,65.38866992503976,25.678256834384865,50.48377558457663,66.66443119907026],[73.05858124521627,64.5479567322997,26.126057142815778,46.29673231972661,63.39897570910515],[62.03827697854326,65.55868720527502,28.68853884173741,46.01063457552604,65.43909780193961],[66.90406266787683,65.59688619955338,26.56670399498812,43.33283057354824,66.36473022470612]]
paths=base/'references'
domains=range(6)
grid={'ted':[.001,.01,.1], 'cauaug':[.001,.0001,.01]}
pilot=17
lock=P('state/locked.json')
def scale(x):
    a=x.amin((2,3),keepdim=True)
    return (x-a)/(x.amax((2,3),keepdim=True)-a).clamp_min(1e-12)
def ck(x,rand=None):
    if rand is None:rand=lambda *size:torch.rand(size,device=x.device)
    for a,b,k in [(1,32,3),(32,32,1),(32,32,3),(32,1,1)]:
        w=rand(b,a,k,k).contiguous(memory_format=torch.channels_last)
        x=F.leaky_relu(F.conv2d(x,w,rand(b),padding=k//2))
    lo=x.amin()
    return (x-lo)/(x.amax()-lo).clamp_min(1e-12)
def ft(x,archive):
    idx=torch.randint(len(archive[0]),(1,),device=x.device)
    mag,std,mean=[torch.index_select(v,0,idx) for v in archive]
    z=torch.fft.ifft2(mag*torch.exp(1j*torch.angle(torch.fft.fft2(x)))).real
    return (z-z.mean((2,3),keepdim=True))/z.std((2,3),keepdim=True).clamp_min(1e-8)*(std*10.)+mean*10.
def akt(p,q):
    # Upstream broadcasts [B,H,W] over [B,1,H,W]. Preserve the sum without a B^2 allocation.
    label=q.argmax(1,keepdim=True)
    wrong=(p.argmax(1,keepdim=True)!=label).float()
    uncertainty=(1-(p*q).sum(1)).detach().sum(0)
    return -(uncertainty*wrong*(p+1.e-5).log().gather(1,label)).sum()/(wrong.sum()+1.)
def kd(logits,target,width):
    return -(target*logits.log_softmax(1)).sum(-1 if width else 1).mean()
def probs(z):return z.softmax(1).clamp(1e-8,1-1e-8)
def agent():
    _,C=cauaug_components(paths/'20261109_focus_cauaug/CauAug_DCMIS')
    z=C()
    z.get_inputs_targets=MethodType(lambda _s,b:b,z)
    for k in ['magnitude','phase','std','mean']:setattr(z,k+'_dataset',[])
    return z
def archive(z,x,seed,k):
    ids=permutation(seed,k,888,len(x))
    batches=((x[torch.as_tensor(ids[j:j+8],device=x.device)],None) for j in range(0,len(x),8))
    z.domain_knowledge_archive(batches,dict(batch_size=8,input_dim_c=1,input_dim_hw=256),dataset_index=k+1,out_path=None)
    v=[torch.stack(getattr(z,key+'_dataset')) for key in ('magnitude','std','mean')]
    assert all(torch.isfinite(a).all() for a in v)
    return v
def forward(net,x):
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        return net(x).float()
class MethodStep(Step):
    def __init__(self,net,key,lam,teacher,bank):
        super().__init__(net,None,8)
        self.cau=key=='cauaug'
        self.lam=lam
        self.teacher=teacher
        self.bank=bank
        self.bn=[a for a in net.modules() if isinstance(a,nn.BatchNorm2d)]
        assert self.bn
    def calculate(self,x,y):
        self.net.zero_grad(set_to_none=True)
        z=forward(self.net,ck(x) if self.cau else x)
        seg=F.cross_entropy(z,y)
        aux=seg.new_zeros(())
        if self.teacher is not None:
            with torch.no_grad():
                old=probs(forward(self.teacher,x))
                synthetic=ft(x,self.bank) if self.cau else torch.randn_like(x)
                previous=probs(forward(self.teacher,synthetic))
            # Keep training batch statistics for synthetic inputs but do not write them to running buffers.
            for m in self.bn:m.track_running_stats=False
            try:pred=forward(self.net,synthetic)
            finally:
                for m in self.bn:m.track_running_stats=True
            aux=kd(z,old,self.cau)+kd(pred,previous,self.cau)
            if not self.cau:aux=aux+akt(probs(z),old)
        loss=seg+self.lam*aux
        loss.backward()
        with torch.no_grad():
            gradients=[p.grad for p in self.params]
            torch._foreach_mul_(gradients,self.lr_tensor)
            torch._foreach_sub_(self.params,gradients)
            return torch.stack([loss,seg,aux]).detach()
def checks():
    fix(891)
    _,_,A,T=ted_components(paths/'20261109_ted_source/TED_DCMIS')
    cau=agent()
    x=torch.rand((4,1,256,256),device='cuda').contiguous(memory_format=torch.channels_last)
    z=torch.randn(4,2,64,64,device='cuda',requires_grad=True)
    p=probs(z);q=probs(torch.randn_like(z))
    u=A(device='cuda:0',gugf=True)(p,q)
    v=akt(p,q)
    torch.testing.assert_close(u,v,atol=2e-5,rtol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(u,z,retain_graph=True)[0],torch.autograd.grad(v,z)[0],atol=1e-7,rtol=1e-4)
    for obj,width in [(T(),False),(cau,True)]:
        torch.testing.assert_close(obj.multi_class_cross_entropy_no_softmax(p,q),kd(z,q,width),rtol=1e-5,atol=1e-6)
    torch.manual_seed(304)
    a=cau.cross_kernel_network(x)
    torch.manual_seed(304)
    torch.testing.assert_close(a,ck(x,lambda *s:torch.rand(*s).cuda()),rtol=5e-5,atol=1e-5)
    bank=archive(cau,x,17,0)
    torch.testing.assert_close(cau.fourier_transformer_generator(x),ft(x,bank),rtol=2e-5,atol=1e-5)
    y=(x[:,0]>.55).long()
    for key in grid:
        n=prepare_net(9).train()
        old=copy.deepcopy(n).requires_grad_(False).train()
        step=MethodStep(n,key,.001,old,bank)
        step.size=4
        for j in range(9):
            out=step(x,y).clone()
            assert torch.isfinite(out).all()
        assert int(n.bn1.num_batches_tracked)==9 and int(old.bn1.num_batches_tracked)==18
        finite(n)
        step.clear()
        log(verified=key,steps=9,stats=out.tolist(),memory=peak())
def fetch(key,k,split):
    assert split!='test' or lock.exists()
    x,y,ends=load('domain',k,split)
    x,y=tensor_to(x,y)
    if key=='cauaug':x=scale(x)
    return x,y,ends
@torch.inference_mode()
def data_for_eval(key,seed,split,n):
    data=[]
    with torch.random.fork_rng(devices=[0]):
        for k in range(n):
            x,y,ends=fetch(key,k,split)
            if key=='cauaug':
                fix(750000+seed*10+k)
                x=torch.cat([ck(u) for u in x.split(1)])
                assert torch.isfinite(x).all()
            data.append((x,y,ends))
    return data
@torch.inference_mode()
def measure(net,data):
    net.eval()
    result=[]
    for x,y,ends in data:
        z=torch.cat([net(u) for u in x.split(16)])
        assert torch.isfinite(z).all()
        c=case_counts(counts_binary(z.argmax(1),y),ends)
        result.append(c)
    return result
def means(cases):
    return [float(np.mean([200*a/(b+c) for a,b,c,_ in site])) for site in cases]
def fit_stage(net,key,seed,k,x,y,lam,bank,label):
    before=int(net.bn1.num_batches_tracked)
    net.train()
    teacher=copy.deepcopy(net).requires_grad_(False).train() if k else None
    step=MethodStep(net,key,lam,teacher,bank)
    fix(910000+100*seed+k)
    n=len(x)
    start=time.time()
    for epoch in range(150):
        step.lr(epoch)
        ids=permutation(seed,k,epoch,n)
        sets=[ids[j:j+8] for j in range(0,n,8)]
        total=torch.zeros(3,device=x.device)
        for xx,yy,_ in indexed(x,y,sets):
            total.add_(step(xx,yy))
        avg=(total/len(sets)).tolist()
        if not all(math.isfinite(z) for z in avg):raise FloatingPointError((label,k,epoch,avg))
        if epoch in (0,1,4,9,24,49,79,99,124,149):
            entry=dict(label=label,site=k+1,epoch=epoch+1,steps=len(sets)*(epoch+1),loss=avg,peak_mib=peak(),elapsed=time.time()-start)
            log(**entry)
            save('state/current.json',dict(entry,at=time.time()))
    step.clear()
    finite(net)
    assert int(net.bn1.num_batches_tracked)==before+150*math.ceil(n/8)
    if teacher is not None:assert int(teacher.bn1.num_batches_tracked)==before+300*math.ceil(n/8)

def run(key,seed,lam,screen):
    label=f'{key}_{seed}_{lam:g}'
    n=3 if screen else 6
    split='val' if screen else 'test'
    assert (screen and seed==pilot) or (lock.exists() and seed in range(1,6) and read(lock)[key]['lambda']==lam)
    output=P('results')/(label+'.json')
    if output.exists():return read(output)
    net=prepare_net(seed)
    assert net.bn1.num_features==32
    data=data_for_eval(key,seed,split,n)
    initial=measure(net,data)
    z=agent() if key=='cauaug' else None
    bank=None
    raw=[]
    for k in range(n):
        # Within a method, the first site has no old model and is identical for all candidates.
        job=f'{key}_{seed}_shared' if k==0 else label
        saved=P('weights')/f'{job}_{k}.pt'
        x,y,ends=fetch(key,k,'train')
        if saved.exists():
            net.load_state_dict(torch.load(saved,map_location='cpu',weights_only=True),strict=True)
        else:
            fit_stage(net,key,seed,k,x,y,lam,bank,label)
            save_torch(saved,net.state_dict())
        assert int(net.bn1.num_batches_tracked)==150*sum(math.ceil(a/8) for a in [301,168,345,166,582,704][:k+1])
        if z is not None and k<n-1:bank=archive(z,x,seed,k)
        del x,y
        counts=measure(net,data)
        raw.append(counts)
        save(P('private')/(label+'.json'),dict(split=split,initial=initial,stages=raw))
        log(finished=label,stage=k+1,split=split,dice=means(counts) if screen else 'stored')
    mat=np.array([means(a) for a in raw])
    diag=mat.diagonal()
    ref=np.asarray(means(initial))
    final=mat[-1]
    metrics=dict(A_Dice=float(final.mean()),acquisition=float(diag.mean()),old_final=float(final[:-1].mean()),
        BWTR=retention(final,diag),
        E_FWT=float((mat-ref)[np.triu_indices(n,1)].mean()))
    if not screen:metrics.update(RMA=float((diag[1:]/REF[seed-1]).mean()))
    row=dict(method=key,seed=seed,weight=lam,split=split,metrics=metrics,initial=ref.tolist(),matrix=mat.tolist(),steps=int(net.bn1.num_batches_tracked))
    save(output,row)
    return row
def main():
    init()
    checks()
    if not lock.exists():
        choice={}
        for key in grid:
            rows=[]
            for wt in grid[key]:
                gc.collect();torch.cuda.empty_cache()
                row=run(key,pilot,wt,True)
                rows.append(row)
            best=max(rows,key=lambda r:r['metrics']['A_Dice'])
            choice[key]={'lambda':best['weight'],'scores':[r['metrics'] for r in rows],'weights':grid[key]}
            log(selected=key,config=choice[key])
        save(lock,choice)
    choice=read(lock)
    scores=defaultdict(list)
    for seed in range(1,6):
        for key in grid:
            gc.collect();torch.cuda.empty_cache()
            row=run(key,seed,choice[key]['lambda'],False)
            assert row['steps']==42750
            scores[key].append(row['metrics'])
            save('results/domain.json',scores)
            log(complete=key,seed=seed)
    summary={}
    for key,records in scores.items():
        assert len(records)==5
        summary[key]={}
        for k in records[0]:
            a=[r[k] for r in records]
            summary[key][k]=dict(mean=statistics.mean(a),sd=statistics.stdev(a)) if None not in a else None
    save('results/domain_summary.json',summary)
    save('state/worker.done',dict(time=time.time(),formal=10,validation=6))
if __name__=='__main__':main()
