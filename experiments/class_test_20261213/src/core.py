"""Fixed-weight, test-only scoring. Only aggregate metrics may leave the protected volume."""
import json, os, sys, time, random
from pathlib import Path as P
from argparse import Namespace
import h5py, numpy as np, torch
base=P(os.environ['ROOT_PATH'])
e=base/'experiments'
archive=base.parent/'results'/'seq-mmwhs'
sys.path.insert(0,str(e/'20261026/code'))
from datasets.seq_mmwhs import SequentialMMWHS
from models.dan import DAN,addController
from models.pnn import Pnn

B=12
OFFSETS=(0,3,5)
LIMITS=(4,6,8)
t0=time.time()
def save(path,value):
    p=P(path)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(value,allow_nan=False,ensure_ascii=False)+'\n')
    tmp.replace(p)
def read(p):return json.loads(P(p).read_text())
def emit(**kw):
    print(json.dumps(dict(elapsed=round(time.time()-t0,2),**kw),allow_nan=False),flush=True)
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def init():
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.32)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    seed_all(1)
    emit(runtime=torch.__version__,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(0),split='test')
def inputs():
    data=[]
    for j,name in enumerate(['myo_lv_la','ra_rv','ao_pa','whole_heart_test']):
        with h5py.File(base/'data'/'MMWHS'/(name+'.h5'),'r') as f:
            ends=(f['patient_info_test'][:].astype(np.int64)+1).tolist()
            x=f['test_images'][...];y=f['test_labels'][...]
        length=100 if j<3 else 150
        assert ends==[length*i for i in range(1,10)]
        assert x.shape==y.shape==(256,256,ends[-1]) and np.isfinite(x).all() and np.isfinite(y).all()
        assert y.min()>=0 and int(y.max())==[3,2,2,7][j]
        xx=torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1),dtype=np.float32)).unsqueeze(1).cuda()
        yy=torch.from_numpy(np.ascontiguousarray(y.transpose(2,0,1),dtype=np.uint8)).cuda()
        data.append((xx,yy,ends))
    emit(test_cases=[len(a[2]) for a in data],slices=[len(a[1]) for a in data])
    return data
def validate_sd(sd):
    if not sd or not isinstance(sd,dict):raise ValueError('invalid state')
    for k,v in sd.items():
        if torch.is_tensor(v) and (v.is_floating_point() or v.is_complex()) and not bool(v.isfinite().all()):
            raise FloatingPointError('non-finite tensor: '+k)
def restore(method,t,sd):
    args=Namespace(model=method,multihead=method=='dan',baseline_size='mid',GPU_ids='0',inputsize=256,
                   controlType='linear',rnk_ratio=.5,lr=.008,lr_decay_rate=.5,lr_decay_epoch=80)
    net=SequentialMMWHS.get_backbone(args)
    if method=='dan':
        model=DAN(net,None,args,None)
        for _ in range(t):addController(model.net,'linear',.5)
        model.current_task=t;model.WHS=False
        net=model.net
    elif method=='pnn':
        model=Pnn(net,None,args,None)
        for col in range(1,t+1):
            model.current_task=col
            model.begin_task(SequentialMMWHS)
        net=model.net
    else:model=net
    net.load_state_dict(sd,strict=True)
    return model.cuda().eval()
def join_pnn(model,x):
    # Match the original single-slice call. Keep axis 1 to prevent cross-slice broadcasting.
    a,b,c=[model(x,i) for i in range(3)]
    bg=((a.argmax(1)==0)&(b.argmax(1)==0)&(c.argmax(1)==0)).unsqueeze(1)
    return torch.cat((bg*c[:,:1],a[:,1:4],b[:,4:6],c[:,6:8]),1)
def counts(pred,lab,n):
    assert pred.shape==lab.shape
    rows=[]
    for c in range(n):
        p=pred==c;g=lab==c
        rows.append(torch.stack([(p&g).sum((1,2)),p.sum((1,2)),g.sum((1,2))],1))
    return torch.stack(rows,1)
def condense(parts,ends,whole):
    arr=torch.cat(parts,0).cpu().numpy()
    assert arr.shape[0]==ends[-1] and np.all(arr[:,:,1:].sum(1)==256**2) and np.all(arr[:,:,0]<=arr[:,:,1:].min(2))
    case=np.stack([arr[l:r].sum(0) for l,r in zip([0]+ends,ends)])
    assert len(case)==9 and (case[:,1:,2]>0).all()
    def dice(x):
        return (2*x[:,:,0]+1e-5)/(x[:,:,1:].sum(2)+1e-5)
    if whole:
        fg=case[:,1:]
        return dict(wcd=100*float(dice(arr).mean()),fg=100*float((2*fg[:,:,0]/fg[:,:,1:].sum(2)).mean()),
                    cases=case.tolist(),slice_sum=dice(arr).sum(0).tolist(),slices=int(len(arr)))
    return dict(dice=100*float(dice(case).mean()),cases=case.tolist())
@torch.inference_mode()
def score(model,method,j,payload):
    x,y,ends=payload[j];parts=[];extra=[];finite=[]
    if method in ('pnn','dan'):
        model.WHS=j==3
        if j==3:model.current_task=3
    for i in range(0,len(x),B):
        v=x[i:i+B];lab=y[i:i+B]
        if j==3 and method=='pnn':
            if not i:
                one=model(v[:1],3)
                assert torch.equal(one,join_pnn(model,v[:1]))
            out=join_pnn(model,v)
        else:out=model(v,j)
        assert out.shape==(len(v),8,256,256)
        finite.append(torch.isfinite(out).all())
        if j==3:
            parts.append(counts(out.argmax(1),lab,8))
            if method=='dan':
                z=[model.net.logits(model.net.features(v,k),k) for k in range(3)]
                alt=torch.cat([z[0][:,:4],z[1][:,4:6],z[2][:,6:8]],1)
                finite.append(torch.isfinite(alt).all())
                extra.append(counts(alt.argmax(1),lab,8))
        else:
            pred=(out[:,:LIMITS[j]].argmax(1)-OFFSETS[j]).clamp_min(0)
            parts.append(counts(pred,lab,LIMITS[j]-OFFSETS[j]))
    if not bool(torch.stack(finite).all()):raise FloatingPointError('non-finite output')
    out=condense(parts,ends,j==3)
    if extra:out['matched']=condense(extra,ends,True)
    return out
def reduced(data):
    r={k:v for k,v in data.items() if k not in ['stages','whole']}
    r['d']=[None if stage is None else [v['dice'] for v in stage] for stage in data['stages']]
    whole=data.get('whole')
    if whole is not None:
        r.update(wcd=whole['wcd'],fg=whole['fg'])
        if 'matched' in whole:r.update(matched_wcd=whole['matched']['wcd'],matched_fg=whole['matched']['fg'])
    return r
