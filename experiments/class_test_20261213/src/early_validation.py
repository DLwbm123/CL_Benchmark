"""Early CPU-only validation readout, independent of the final GPU selector."""
import os,signal,time,resource
from statistics import mean
from core import P,torch,base,h5py,np,read,save,emit,OFFSETS,LIMITS
from projector import new_model
from transitions import weights
def valves():
    items=[]
    for t,task in enumerate(('myo_lv_la','ra_rv','ao_pa')):
        with h5py.File(base/'data'/'MMWHS'/(task+'.h5'),'r') as f:
            assert (f['patient_info_val'][:]+1).tolist()==[100,200]
            a=f['val_images'][...];b=f['val_labels'][...]
        assert a.shape==b.shape==(256,256,200) and np.isfinite(a).all()
        assert set(np.unique(b))==set(range(LIMITS[t]-OFFSETS[t]))
        x=torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1),dtype=np.float32)).unsqueeze(1)
        y=torch.from_numpy(np.ascontiguousarray(b.transpose(2,0,1),dtype=np.uint8)).reshape(2,-1)
        items.append((x,y))
    return items
@torch.inference_mode()
def measure(net,items):
    local=[];fg=[]
    for t,(x,y) in enumerate(items):
        lo=OFFSETS[t];hi=LIMITS[t]
        loc=[];all8=[]
        for batch in x.split(12):
            z=net(batch.contiguous(memory_format=torch.channels_last),t)
            assert z.shape==(len(batch),8,256,256) and torch.isfinite(z).all()
            # Max over the last contiguous dimension.
            z=z.permute(0,2,3,1)
            loc.append((z[:,:,:,:hi].argmax(-1)-lo).clamp_min(0).byte())
            all8.append(z.argmax(-1).byte())
            net.act.clear()
        for maps,mode in ((loc,False),(all8,True)):
            a=torch.cat(maps,0).reshape(2,-1)
            scores=[]
            for j in range(int(mode),hi-lo):
                guess=a==(j+lo if mode else j);truth=y==j
                assert (truth.sum(1)>0).all()
                smooth=0. if mode else 1e-5
                dice=(2.*(guess&truth).sum(1).double()+smooth)/((guess.sum(1)+truth.sum(1)).double()+smooth)
                scores.append(float(dice.mean())*100)
            (fg if mode else local).append(mean(scores))
    return dict(local=local,foreground=fg,A=mean(local),d33=local[2],fg=mean(fg))

def main():
    remain=int(float(P('state/start').read_text())+22*3600-time.time()-120)
    assert remain>0 and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert read('state/control_04.json')['used']<7e9
    signal.alarm(min(1500,remain))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(2**20,2**20))
    torch.set_num_threads(16);torch.set_num_interop_threads(1)
    items=valves()
    records=[]
    net,_=new_model(1,'cpu')
    net=net.eval().to(memory_format=torch.channels_last)
    for i in (1,2,3):
        for key in ('F','CE'):
            sd=weights(key,i,2)
            net.load_state_dict(sd,strict=True)
            out=measure(net,items)
            record=dict(setting=key,seed=i,split='val',**out)
            records.append(record)
            save('state/early_validation.json',records)
            emit(**record)
    emit(complete=True,trained=False)
if __name__=='__main__':main()
