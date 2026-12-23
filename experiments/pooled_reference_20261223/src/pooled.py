"""One pooled dataset. Equal patient weights within each site, equal weights across sites."""
from engine import *
C=read('config.json')
ROOT=P.cwd()
assert NAMES==C['sites'] and C['seeds']==[1,2,3,4,5]
assert C['train_pool']==sum(C['train'])==2266 and C['batch']==8 and C['epochs']==150
assert C['lr']==[.008,.004] and C['decay_after']==80 and C['updates']==42600
assert C['primary']=='last' and C['sensitivity']=='validation'
assert C['device_index']==int(os.environ['DEVICE_INDEX'])==4

def ce(logits,y):
    # For two classes this is the mean pixelwise cross entropy, using an explicit binary target.
    target=torch.stack([1-y,y],dim=1).to(logits.dtype)
    return -(target*logits.log_softmax(1)).sum(1).mean()

def model(seed):
    net=prepare_net(seed)
    assert sum(v.numel() for v in net.parameters())==2915808
    return net

def pool():
    assert not P('state/locked.json').exists()
    pairs=[]
    for k in range(6):
        x,y,ends=load('domain',k,'train')
        assert len(ends)==C['patients']['train'][k] and len(x)==C['train'][k]
        assert int(y.max())==1 and int(y.min())==0
        pairs.append((x,y))
    x,y=(torch.cat(batch,0) for batch in zip(*pairs))
    assert len(x)==len(y)==2266
    return tensor_to(x,y)

def dataset(split):
    assert split in ('val','test')
    ds=[]
    for k in range(6):
        x,y,ends=load('domain',k,split)
        assert len(ends)==C['patients'][split][k]
        ds.append((x.cuda().contiguous(memory_format=torch.channels_last),y.cuda(),ends))
    return ds

def reduce_scores(raw):
    sites=[sum(200*t/(p+g) for t,p,g,m in site)/len(site) for site in raw]
    assert len(sites)==6 and min(sites)>=0 and max(sites)<=100
    return sum(sites)/6,sites

@torch.no_grad()
def score(net,ds):
    training=net.training
    bn=[x for x in net.modules() if isinstance(x,torch.nn.BatchNorm2d)]
    assert all(x.track_running_stats for x in bn)
    saved=[v.detach().clone() for v in net.buffers()]
    net.eval()
    arrays=[];valid=torch.tensor(True,device='cuda')
    for x,y,ends in ds:
        batch=[]
        for k in range(0,len(x),16):
            logits=net(x[k:k+16])
            assert logits.dtype==torch.float32 and logits.shape[1]==2
            valid.logical_and_(logits.isfinite().all())
            batch.append(counts_binary(logits.argmax(1),y[k:k+16]))
        arrays.append((torch.cat(batch),ends))
    assert bool(valid)
    assert all(torch.equal(v,item) for v,item in zip(net.buffers(),saved))
    net.train(training)
    raw=[case_counts(arr,ends) for arr,ends in arrays]
    avg,sites=reduce_scores(raw)
    return avg,sites,raw

def copy_model(net):
    return {k:x.detach().clone() for k,x in net.state_dict().items()}

def counters(net,iteration):
    counts=[int(t.num_batches_tracked) for t in net.modules() if isinstance(t,torch.nn.BatchNorm2d)]
    assert counts and set(counts)=={iteration},(counts,iteration)

def batches(seed,epoch):
    order=permutation(seed,0,epoch,2266)
    assert np.array_equal(np.sort(order),np.arange(2266))
    parts=[order[k:k+8] for k in range(0,2266,8)]
    assert len(parts)==284 and len(parts[-1])==2
    return parts

def checkpoint(seed,policy):
    assert policy in ('last','validation')
    return P('weights')/f'{seed}_{policy}.pt'
def done(seed):return P('state')/f'fit_{seed}.json'
def load_weight(net,path,step):
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    finite(net)
    counters(net,step)
