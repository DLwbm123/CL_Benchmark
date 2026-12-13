"""Validation uses two volumes per local task, with no whole-heart supervision."""
from core import torch,base,h5py,np,P,OFFSETS,LIMITS,validate_sd,restore,read,save
from search_spec import OPTIONS
from statistics import mean
def folder(key,seed):
    assert key in OPTIONS and seed in range(1,6)
    return P('variants')/(key+'_'+str(seed))
def path(key,seed,t):
    assert t in (0,1,2)
    if not t:return P('weights')/f'{seed}_1_common/latest.pt'
    if key=='F':return P('weights')/f'{seed}_{t+1}_uce/latest.pt'
    return folder(key,seed)/f's{t+1}.pt'
def frozen(key,seed,t):
    sd=torch.load(path(key,seed,t),map_location='cpu',weights_only=True)
    validate_sd(sd)
    assert int(sd['bn1.num_batches_tracked'])==28201*(t+1)
    return sd

def val_data():
    records=[]
    for t,n in enumerate(('myo_lv_la','ra_rv','ao_pa')):
        with h5py.File(base/'data/MMWHS'/(n+'.h5'),'r') as f:
            assert (f['patient_info_val'][:]+1).tolist()==[100,200]
            x=f['val_images'][...];y=f['val_labels'][...]
        assert x.shape==y.shape==(256,256,200) and np.isfinite(x).all() and np.isfinite(y).all()
        assert set(np.unique(y).tolist())==set(range(LIMITS[t]-OFFSETS[t]))
        x=torch.from_numpy(np.ascontiguousarray(x.transpose((2,0,1)),dtype=np.float32)).unsqueeze(1).cuda()
        y=torch.from_numpy(np.ascontiguousarray(y.transpose((2,0,1)),dtype=np.uint8)).cuda()
        records.append((x,y))
    return records

@torch.inference_mode()
def evaluate_val(key,seed,dataset):
    model=restore('gpm',2,frozen(key,seed,2))
    local=[];joint=[]
    for t,(x,y) in enumerate(dataset):
        n=LIMITS[t]-OFFSETS[t]
        a=[];b=[]
        for left in range(0,len(x),12):
            yhat=model(x[left:left+12],t)
            assert yhat.shape[1:]==(8,256,256) and torch.isfinite(yhat).all()
            a.append((yhat[:,:LIMITS[t]].argmax(1)-OFFSETS[t]).clamp_min(0))
            b.append(yhat.argmax(1))
        def score(maps,channels):
            pred=torch.cat(maps,0).reshape(2,-1)
            ref=y.reshape(2,-1)
            parts=[]
            for c in range(1 if channels else 0,n):
                guess=pred==(c+OFFSETS[t] if channels else c)
                truth=ref==c
                assert (truth.sum(1)>0).all()
                smooth=0. if channels else 1e-5
                parts.append((2.*(guess&truth).sum(1).double()+smooth)/((guess.sum(1)+truth.sum(1)).double()+smooth))
            return 100*float(torch.stack(parts,1).mean())
        local.append(score(a,False))
        joint.append(score(b,True))
    return dict(setting=key,seed=seed,split='val',local=local,foreground=joint,A=mean(local),d33=local[2],fg=mean(joint))

def validate(key,seed):
    dest=folder(key,seed)/'val.json'
    if not dest.exists():
        dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        save(dest,evaluate_val(key,seed,val_data()))
    r=read(dest)
    assert r['setting']==key and r['seed']==seed and r['split']=='val'
    return r
