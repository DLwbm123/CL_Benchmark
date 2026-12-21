"""Within-seed prostate mask control. Same slice stream, fixed endpoint, crossed rescoring."""
from engine import *
from worker import means,measure
import statistics
catalog=read('state/labels_verified.json')
previous=e/'20261215_03'
methods=['sgd','ewc','er']
def read_masks(k,split):
    x,y,ends=load('domain',k,split)
    with h5py.File(data/'Domain_Prostate'/(NAMES[k]+'.h5'),'r') as h:
        a=h[split+'_labels'][...]
        assert np.min(np.abs(a-.5))>=.0625
        z=torch.from_numpy(np.ascontiguousarray(np.moveaxis(a>.5,-1,0),dtype=np.uint8))
    assert catalog[NAMES[k]]['split'][split]==[len(ends),len(y),int(y.sum()),int(z.sum())]
    return x,(y,z),ends
def historical(m,s,branch):
    return s==1 and branch==0 and m in ['sgd','er']
def file(m,s,branch,k):
    if historical(m,s,branch):
        return previous/'weights'/f'o0_{m}_1_t{k+1}.pt'
    return P('weights')/f'p{s}_{m}_{branch}_{k}.pt'
def restore(net,m,s,branch,k):
    net.load_state_dict(torch.load(file(m,s,branch,k),weights_only=True,map_location='cpu'),strict=True)
    finite(net)
def check_history():
    assert len(catalog)==6
    for m in ('sgd','er'):
        rec=read(previous/'state'/f'o0_{m}_1.json')
        assert rec['order']==[1,2,3,4,5,6]
        assert sum(r['updates'] for r in rec['stages'])==42750
        for k,r in enumerate(rec['stages']):
            assert r['epoch']==150 and r['method']==m and r['seed']==1 and r['site']==NAMES[k]
            assert file(m,1,0,k).exists()
def train(m,s,branch):
    label=f'p{s}_{m}_{branch}'
    done=P('state')/(label+'.json')
    if done.exists():return
    if historical(m,s,branch):
        save(done,dict(historical=True,steps=42750))
        return
    prior=anchor=None
    net=prepare_net(s)
    mem=Reservoir(s) if m=='er' else None
    steps=0;extra=0
    for k in range(6):
        x,bysplit,_=read_masks(k,'train')
        x,y=tensor_to(x,bysplit[branch])
        del bysplit
        saved=file(m,s,branch,k)
        if m=='ewc' and k==0:
            restore(net,'sgd',s,branch,0)
        else:
            def loss(z,truth):
                ce=F.cross_entropy(z,truth)
                if prior is None:return ce
                return ce+(prior*(vector(net.parameters())-anchor).square()).sum()
            fit(net,x,y,s,k,loss,mem=mem,context=label+'_'+str(k),trace='state/current.json')
        if m=='ewc':
            prior,anchor=fisher(net,x,y,s,k,None if prior is None else .1*prior)
            extra+=len(x)
        steps+=150*math.ceil(len(x)/8)
        assert int(net.bn1.num_batches_tracked)==steps+extra
        finite(net)
        save_torch(saved,net.state_dict())
        del x,y
    assert steps==42750
    save(done,dict(historical=False,steps=steps))
def evaluate(m,s):
    output=P('results')/f'paired_{m}_{s}.json'
    if output.exists():return read(output)
    assert all((P('state')/f'p{s}_{m}_{b}.json').exists() for b in range(2))
    ds=[read_masks(k,'test') for k in range(6)]
    net=prepare_net(s).eval()
    values={}
    for b in [0,1]:
        rows=[[],[]]
        for k in range(6):
            restore(net,m,s,b,k)
            with torch.inference_mode():
                per=[[],[]]
                for x,yy,ends in ds:
                    z=torch.cat([net(u.cuda().contiguous(memory_format=torch.channels_last)) for u in x.split(16)])
                    assert torch.isfinite(z).all()
                    pred=z.argmax(1).cpu()
                    for j in range(2):
                        per[j].append(case_counts(counts_binary(pred,yy[j]),ends))
                for j in range(2):rows[j].append(means(per[j]))
                save(P('private')/f'p{s}_{m}_{b}_{k}.json',per)
        for j in range(2):
            mat=np.asarray(rows[j])
            d=mat.diagonal()[:-1];sel=d>0
            values[str(b)+str(j)]=dict(A_Dice=float(mat[-1].mean()),matrix=rows[j],
                    BWTR=float(100*(mat[-1,:-1][sel]/d[sel]-1).mean()) if sel.any() else None)
    save(output,values)
    return values
def main():
    init()
    check_history()
    # Same backend settings as the same-stream training jobs used for seed one.
    torch.backends.cudnn.deterministic=False
    torch.backends.cudnn.allow_tf32=True
    for k in range(6):read_masks(k,'val')
    raw={}
    for s in range(1,6):
        for m in methods:
            for b in ([0,1] if s%2 else [1,0]):
                gc.collect();torch.cuda.empty_cache()
                train(m,s,b)
            raw[m,s]=evaluate(m,s)
            log(pair=[m,s],complete=True)
        stats=[]
        for name in methods:
            for a,b in [('11','00'),('01','00'),('11','01'),('10','00')]:
                for key in ['A_Dice','BWTR']:
                    vals=[raw[name,j] for j in range(1,s+1)]
                    if any(v[c][key] is None for v in vals for c in (a,b)):continue
                    dif=[v[a][key]-v[b][key] for v in vals]
                    stats.append(dict(method=name,comparison=a+'-'+b,metric=key,n=s,mean=statistics.mean(dif),sd=statistics.stdev(dif) if s>1 else None))
        save('results/label_summary.json',stats)
    save('state/labels.done',dict(time=time.time(),pairs=15,old=2,trained=28))
if __name__=='__main__':main()
