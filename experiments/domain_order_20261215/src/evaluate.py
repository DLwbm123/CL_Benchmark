"""Read out all stages from fixed files. No checkpoint selection or training."""
from engine import *
from design import result
init()
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.deterministic=True
cfg=read('state/schedule.json')
assert cfg['orders']==[list(map(int,t))for t in result]and cfg['seeds']==[1]
ref=P(os.environ.get('REUSE_PATH',str(e/'20261212_four')))
sources=[]
for oi,order in enumerate(cfg['orders']):
    src=ref if oi in cfg['reuse'] else P('.')
    for method in cfg['methods']:
        key=f'o{oi}_{method}_1'
        state=read(src/'state'/(key+'.json'))
        assert state['order']==order and len(state['stages'])==6
        n=0;steps=0
        for j,(rec,site) in enumerate(zip(state['stages'],order)):
            assert rec['position']==j+1 and rec['site']==NAMES[site-1]and rec['method']==method
            assert rec['seed']==1 and rec['epoch']==len(rec['loss'])==150 and all(map(math.isfinite,rec['loss']))
            assert rec['slices']==[301,168,345,166,582,704][site-1]
            assert rec['patients']==[7,7,18,7,18,11][site-1]
            assert rec['updates']==150*math.ceil(rec['slices']/8)
            n+=rec['slices'];steps+=rec['updates']
            assert rec['bn']==steps+(n if method=='ewc' else 0)
            assert rec['shared_first']==(method=='ewc' and j==0)
            assert (src/'weights'/(key+f'_t{j+1}.pt')).is_file()
        assert steps==42750
        sources.append((oi,order,src,method,key))
assert len(sources)==30
payload=[]
for k in range(6):
    x,y,ends=load('domain',k,'test')
    payload.append((x.cuda(),y.cuda(),ends))
assert [len(p[2])for p in payload]==[3,3,8,4,8,5]
@torch.inference_mode()
def predict(net):
    net.eval()
    out=[]
    for x,y,ends in payload:
        stats=[];ok=torch.tensor(True,device='cuda')
        for a in range(0,len(x),16):
            z=net(x[a:a+16])
            ok.logical_and_(z.isfinite().all())
            stats.append(counts_binary(z.argmax(1),y[a:a+16]))
        assert bool(ok)
        out.append(case_counts(torch.cat(stats),ends))
    return out
fix(1)
net=resunet32('mid').cuda()
save('private/initial.json',predict(net))
for oi,order,src,method,key in sources:
    dest=P('private')/(key+'.json')
    if dest.exists():
        checks=read(dest)
        assert checks['order']==order and checks['method']==method and len(checks['stages'])==6
        continue
    fix(1);net=resunet32('mid').cuda()
    out=[]
    for t in range(6):
        state=torch.load(src/'weights'/(key+f'_t{t+1}.pt'),map_location='cpu',weights_only=True)
        net.load_state_dict(state,strict=True)
        finite(net)
        old=int(net.bn1.num_batches_tracked)
        out.append(predict(net))
        assert old==int(net.bn1.num_batches_tracked)
    save(dest,dict(order=order,method=method,seed=1,source='reuse'if oi in cfg['reuse']else'fit',stages=out))
    log(complete=key,elapsed=time.time()-t0,peak=peak())
log(done=True)
