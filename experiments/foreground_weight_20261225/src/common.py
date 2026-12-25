import os,sys,json,time,random,math
from pathlib import Path as P
import numpy as np
import h5py,torch
from torch.nn import functional as F
root=P.cwd()
base=P(os.environ['ROOT_PATH'])
old=base.parent/'results'
e=base/'experiments'
code=e/'20261026/code'
data=base/'data'
source=e/'20261110_alignment_window'
sys.path.insert(0,str(code))
NAMES=['BIDMC','HK','ISBI','UCL','ISBI_1.5','I2CVB']
ORDERS=[[1,2,3,4,5,6],[6,5,4,3,2,1],[3,5,6,4,1,2]]
DIVS={'domain':('Domain_Prostate',NAMES),'organ':('Task_incre',['UtahI','UCL','Lits','brain']),'class':('MMWHS',['myo_lv_la','ra_rv','ao_pa','whole_heart_test'])}
def save(path,obj):
    file=P(path);temp=file.with_suffix(file.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(file)
def read(path):return json.loads(P(path).read_text())
def log(**details):print(json.dumps(dict(seconds=round(time.time()-t0,2),**details),allow_nan=False),flush=True)
def fix(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def init():
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    fix(1)
    log(physical=int(os.environ['DEVICE_INDEX']),torch=torch.__version__,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(0))
def load(s,k,split):
    folder,files=DIVS[s];filename=data/folder/(files[k]+'.h5')
    with h5py.File(filename,'r') as f:
        ends=(np.asarray(f['patient_info_'+split][:],dtype=np.int64)+1).tolist()
        x=f[split+'_images'][...]; y=f[split+'_labels'][...]
        assert x.shape==y.shape and x.shape[:2]==(256,256)
        assert np.isfinite(x).all() and np.isfinite(y).all() and y.min()>=0 and y.max()<=(7 if s=='class' else 1)
        x=np.ascontiguousarray(np.moveaxis(x,-1,0),dtype=np.float32)
        y=np.ascontiguousarray(np.moveaxis(y,-1,0),dtype=np.uint8)
    assert x.shape[0]==ends[-1] and min(np.diff([0]+ends))>=0
    if (s,k,split)==('organ',3,'train'):
        assert len(ends)==50 and len(set(ends)-{0})==45 and len(x)==1963
        ends=sorted(set(ends)-{0})
    assert min(np.diff([0]+ends))>0
    if s=='domain':
        expected={'train':[301,168,345,166,582,704],'test':[126,72,158,100,254,320],'val':[94,48,75,52,130,192]}
        assert len(x)==expected[split][k]
    if s=='class' and split=='train':
        assert int(y.max())==[3,2,2][k]
        y[y>0]+=[0,3,5][k]
    return torch.from_numpy(x).unsqueeze(1),torch.from_numpy(y),ends
def counts_binary(pred,y):
    assert pred.shape==y.shape and pred.ndim==3
    pred=pred.bool();y=y.bool()
    return torch.stack([v.sum((1,2),dtype=torch.int64) for v in [pred&y,pred,y]],1)
def case_counts(z,ends):
    z=z.cpu().numpy()
    assert len(z)==ends[-1]
    out=np.array([z[l:r].sum(0).tolist()+[(r-l)*256**2] for l,r in zip([0]+ends,ends)])
    assert out[:,2].min()>0 and np.all(out[:,0]<=np.minimum(out[:,1],out[:,2]))
    return out.tolist()
def micro(counts):
    tp,pr,gt,_=np.asarray(counts).sum(0)
    return float(2*tp/(pr+gt))
def peak():return round(torch.cuda.max_memory_reserved()/2**20)
def finite(net):
    scores=[x.isfinite().all() for x in net.state_dict().values() if x.is_floating_point()]
    if not torch.stack(scores).all():raise FloatingPointError('nonfinite parameter or buffer')
t0=time.time()
