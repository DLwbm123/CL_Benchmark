"""Bounded split provenance audit after the archived Class-CL reference failed on test."""
from common import *
from argparse import Namespace
from ast import literal_eval
from datasets.seq_mmwhs import SequentialMMWHS
from models.dan import DAN,addController
import re
init()
evidence=read('summary/class_reference.json')
assert evidence['val']['gap']<=.1 and evidence['test']['gap']>.1
shift=[0,3,5];limit=[4,6,8]
check_batch=os.environ.get('STEP','').endswith(':batch1')
batch=1 if check_batch else 12
payload={}
for part,n in [('val',2),('test',9)]:
    if check_batch and part=='test':continue
    payload[part]=[]
    for j in range(3):
        x,y,ends=load('class',j,part)
        assert len(ends)==n and int(y.max())==limit[j]-shift[j]-1
        payload[part].append((x.cuda(),y.cuda(),ends))
def reference(folder,slot,s):
    for file in sorted(folder.glob(f'test_{slot}_2*.log'),reverse=True):
        st=file.read_text(errors='ignore')
        if not all(z in st[:1500] for z in [f'seed={s},','n_epochs=150',f'seq-mmwhs/{folder.name}/{slot}']):continue
        found=re.findall(r'^\s*Results:\s*(\[\[.*\]\])\s*$',st,re.M)
        if not found:continue
        mat=literal_eval(found[-1])
        if len(mat)==3 and all(len(v)==3 and all(math.isfinite(n) and 0<=n<=1.000001 for n in v) for v in mat):
            return [[100*w for w in v[:t+1]] for t,v in enumerate(mat)]
    raise RuntimeError('No complete matching log for '+folder.name+' '+slot)
def restore(name,s,t):
    method='lwf' if name=='stable' else ('er' if name=='er_ml' else name)
    args=Namespace(model=method,multihead=method=='dan',baseline_size='mid',GPU_ids='0',
                   controlType='linear',rnk_ratio=.5,lr=.008,lr_decay_rate=.5,lr_decay_epoch=80)
    net=SequentialMMWHS.get_backbone(args)
    m=None
    if name=='dan':
        m=DAN(net,None,args,None)
        net=m.net
        for _ in range(t):addController(net,'linear',.5)
        m.current_task=t;m.WHS=False
    slot=('ml-' if name=='er_ml' else '')+f'{s:03d}'
    folder=old/'seq-mmwhs'/method
    path=folder/slot/f'T{t}_latest.pth' if t==0 or name!='stable' else P('weights')/f'stable_class_{s}_t{t+1}.pt'
    sd=torch.load(path,map_location='cpu',weights_only=True)
    net.load_state_dict(sd,strict=True);net.cuda().eval();finite(net)
    if m is not None:m.cuda().eval()
    return (net if m is None else m),folder,slot
@torch.inference_mode()
def cases(net,part,j):
    x,y,ends=payload[part][j];rows=[]
    for i in range(0,len(x),batch):
        z=net(x[i:i+batch],j)
        assert z.shape[1]==8 and torch.isfinite(z).all()
        labels=y[i:i+batch]
        pred=(z[:,:limit[j]].argmax(1)-shift[j]).clamp_min(0)
        byclass=[]
        for c in range(limit[j]-shift[j]):
            p=pred==c;g=labels==c
            byclass.append(torch.stack([(p&g).sum((1,2)),p.sum((1,2)),g.sum((1,2))],1))
        rows.append(torch.stack(byclass,1))
    x=torch.cat(rows).cpu().numpy()
    arr=np.stack([x[l:r].sum(0) for l,r in zip([0]+ends,ends)])
    assert np.all(arr[:,:,0]<=arr[:,:,1:].min(2)) and np.all(arr[:,:,1].sum(1)==arr[:,:,2].sum(1))
    return (100*np.mean((2*arr[:,:,0]+1e-5)/(arr[:,:,1]+arr[:,:,2]+1e-5),axis=1)).tolist()
if check_batch:
    summary=[]
    for seed in range(1,6):
        prev=read(f'private/local_dan_{seed}.json')
        values=[]
        for t in range(3):
            net,folder,slot=restore('dan',seed,t)
            values.append([float(np.mean(cases(net,'val',j))) for j in range(t+1)])
        assert prev['archived']==reference(folder,slot,seed)
        gap=abs(np.hstack(values)-np.hstack(prev['archived']))
        orig=np.vstack(sum(prev['values']['val'],[])).mean(1)
        change=float(np.max(abs(np.hstack(values)-orig)))
        summary.append(dict(seed=seed,stage_values=values,max_val_delta=float(gap.max()),
                            max_difference_from_batch12=change,matched_cells=int((gap<=.1).sum())))
        log(complete_seed=seed,max_gap=float(gap.max()))
    save('summary/class_batch1.json',dict(batch=1,threshold_pp=.1,diagnostic='dan',rows=summary))
    log(done=True)
    raise SystemExit(0)
for name in ['stable','sgd','er','er_ml','mib','rma','joint','dan']:
    for seed in range(1,6):
        dest=P('private')/f'local_{name}_{seed}.json'
        if dest.exists():
            assert read(dest)['seed']==seed and read(dest)['method']==name
            continue
        fix(seed)
        parts=['test'] if name=='stable' else ['val','test']
        output=dict(method=name,seed=seed,values={p:[] for p in parts})
        for t in range(3):
            net,folder,slot=restore(name,seed,t)
            if name!='stable' and t==0:output['archived']=reference(folder,slot,seed)
            for p in parts:
                row=[cases(net,p,j) for j in range(t+1)]
                output['values'][p].append(row)
            del net
        if name=='stable' and seed==5:
            assert abs(np.mean(output['values']['test'][0][0])-evidence['test']['loaded'][0][0])<1.e-6
        save(dest,output);log(finished=name,seed=seed,peak=peak())
log(done=True)
