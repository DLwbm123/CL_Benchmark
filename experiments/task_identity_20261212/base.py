"""Restore archived models and compute case-level scores."""
import os,sys,json,re,ast
from pathlib import Path
from argparse import Namespace
import h5py
import numpy as np
import torch
import torch.nn.functional as F
out=Path.cwd()
base=Path(os.environ["ROOT_PATH"])
code=base/"experiments/20261026/code"
sam=base/"experiments/20261208_organ/run67"
os.environ.update(REFERENCE_CODE=str(code),BUNDLE_DATA=str(base/"data"))
sys.path[:0]=[str(code),str(sam)]
os.chdir(sam)
import worker as w
os.chdir(out)
from datasets.seq_task_incre import SequentialTaskIncre
from models.dan import DAN,addController
from models.cit_organ import OrganCitNet
from functools import lru_cache
torch.set_num_threads(2)
torch.backends.cudnn.deterministic=True
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
methods=['sgd','ewc_on','er','dan','cit_organ','O2']
def locations(m,i):
    if m=='O2':
        p=sam/'formal'/f's{i}_O2'
        ref=json.loads((p/'test.private.json').read_text())
        return p,[[r['score'] for r in ref[str(t+1)][:t+1]] for t in range(4)]
    if m=='cit_organ':
        p=base/'experiments/20261026/runs'/f'cit_organ_s{i}'/'checkpoints'
        log=p.parent/'test.log'
    else:
        p=base.parent/'results'/'seq-taskincre'/m/f'{i:03d}'
        log=sorted(p.parent.glob(f'test_{i:03d}_*.log'))[-1]
    values=ast.literal_eval(re.findall(r'Results: (\[\[.+?\]\])',log.read_text())[-1])
    assert len(values)==4
    return p,values

def build(m,p,t):
    if m=='O2':
        net=w.Model('O2',8,16,'organ')
        state=torch.load(p/f's{t+1:02d}.pt',map_location='cpu',weights_only=True)
        assert state['stage']==t+1
        w.restore(net,state['delta'])
    else:
        state=torch.load(p/f'T{t}_latest.pth',map_location='cpu',weights_only=True)
        args=Namespace(model=m,multihead=True,baseline_size='mid',controlType='linear',
                       rnk_ratio=.5,lr=.008,lr_decay_rate=.5,lr_decay_epoch=80,GPU_ids='0')
        net=SequentialTaskIncre.get_backbone(args)
        if m=='dan':
            net=DAN(net,None,args,None).net
            for _ in range(t):addController(net,'linear',.5)
        if m=='cit_organ':
            cfg=json.loads((p.parent/'test.json').read_text())
            net=OrganCitNet(net,cfg['cit_heads'],cfg['cit_dropout'],cfg['cit_feature_stride'],
                           foreground_classes=4,feature_width=net.last['0'].in_channels)
            net.register_buffer('seen_tasks',torch.tensor(0,dtype=torch.long))
            state={k[4:]:v for k,v in state['model'].items() if k.startswith('net.')}
            assert int(state['seen_tasks'])==t+1
        net.load_state_dict(state,strict=True)
    return net.cuda().eval()

@lru_cache(None)
def data(k,split):
    with h5py.File(base/'data'/'Task_incre'/(w.FILES['organ'][1][k]+'.h5'),'r') as h:
        ends=h['patient_info_'+split][:].astype(int)+1
        def get(key,dtype):
            return torch.from_numpy(np.ascontiguousarray(h[split+key][:].transpose(2,0,1),dtype=dtype)).cuda()
        x=get('_images',np.float32)
        y=get('_labels',np.uint8) if split=='test' else None
    if k==3 and split=='train':
        # The archive encodes empty blocks with repeated inclusive end offsets.
        lengths=np.diff(np.r_[0,ends])
        assert len(x)==1963 and len(ends)==50 and (lengths==0).sum()==5
        assert (lengths>=0).all() and lengths[lengths>0].sum()==len(x)
        ends=ends[lengths>0]
    assert ends[-1]==len(x) and min(np.diff(np.r_[0,ends]))>0
    return x,y,list(zip(np.r_[0,ends[:-1]].tolist(),ends.tolist()))

def encode(model,m,x):
    x=x[:,None]
    if m=='O2':
        lo,hi=x.amin((2,3),keepdim=True),x.amax((2,3),keepdim=True)
        z=(255*((x-lo)/(hi-lo).clamp_min(1e-6)).expand(-1,3,-1,-1)-model.mean)/model.std
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return model.encoder(z)
    net=model.backbone if m=='cit_organ' else model
    # Default alpha=0 throughout DAN's fixed first branch.
    z=net.conv2(F.relu(net.bn1(net.conv1(x))))
    return net.bridge(net.residual_conv_2(net.residual_conv_1(z)))

@torch.no_grad()
def features(net,m,bundle):
    x,_,blocks=bundle
    rows=torch.cat([encode(net,m,v).float().mean((-1,-2)) for v in x.split(32)]).cpu().numpy().astype('float64')
    assert np.isfinite(rows).all()
    return np.stack([rows[a:b].mean(0) for a,b in blocks])

@torch.no_grad()
def scores(net,m,k,bundle):
    x,y,blocks=bundle
    if m=='O2':
        net.head.select(k)
        preds=[]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for l,r in blocks:
                for v in x[l:r].split(8):
                    preds.append(net(v)[:,0]>0)
        pred=torch.cat(preds)
    else:
        def forward(v):
            if m=='dan':return net.logits(net.features(v[:,None],k),k)
            return net(v[:,None],k)
        pred=torch.cat([forward(v).argmax(1).bool() for v in x.split(24)])
    y=y.bool()
    stats=torch.stack([p.sum((1,2)) for p in (pred&y,pred,y)]).cpu().numpy()
    fg=[];legacy=[]
    for l,r in blocks:
        tp,npos,ntrue=stats[:,l:r].sum(1)
        total=(r-l)*256**2
        assert ntrue>0
        fg.append(2*tp/(npos+ntrue))
        eps=1e-5
        legacy.append(((2*tp+eps)/(npos+ntrue+eps)+(2*(total-npos-ntrue+tp)+eps)/(2*total-npos-ntrue+eps))/2)
    return np.asarray(fg),float(np.mean(fg if m=='O2' else legacy))

def verify(net,m,k,ref):
    fg,old=scores(net,m,k,data(k,'test'))
    err=abs(old-ref)
    if not err<=.001: raise ValueError((m,k,old,ref,err))
    return fg,err,old
