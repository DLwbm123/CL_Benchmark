"""Recover the precise train block order and verify all projected seven-class labels."""
from core import P,torch,np,base,h5py,save,read
TASKS=('myo_lv_la','ra_rv','ao_pa')
OFFSETS=(0,3,5); LIMITS=(4,6,8)
N=4500
def cohort():
    a=read('state/cohort.json')
    assert a['patients']==[45,6,9] and a['full_blocks']==45 and a['split_intersections']==[0]*3
    assert a['test_order_matches'] and a['minimum_dice']>=.99999 and a['minimum_margin']>.03
    assert a['matched_blocks']==87 and a['code_order']==[205,420,500,550,600,820,850]
    return a
def path(task):return base/'data'/'MMWHS'/(task+'.h5')
def bounds(f):
    assert f['train_images'].shape==f['train_labels'].shape==(256,256,1500)
    assert (f['patient_info_train'][:].astype(int)+1).tolist()==list(range(100,1501,100))
def check():
    a=cohort()
    exact=[];count=np.zeros(8,dtype=np.int64)
    with np.load('private/masks.npz',allow_pickle=False) as labels:
        assert len(labels.files)==45
        for t,name in enumerate(TASKS):
            passed=0
            with h5py.File(path(name),'r') as f:
                bounds(f)
                original=f['train_labels'][...].transpose(2,0,1)
                assert np.issubdtype(original.dtype,np.integer)
            diff=0
            for i in range(15):
                z=labels[f'block_{t*15+i:02d}']
                assert z.dtype==np.uint8 and z.shape==(100,256,256)
                hist=np.bincount(z.ravel(),minlength=8)
                assert len(hist)==8 and (hist>0).all()
                count+=hist
                from_full=np.where((z>OFFSETS[t])&(z<LIMITS[t]),z-OFFSETS[t],0)
                match=int(np.count_nonzero(original[100*i:100*i+100]!=from_full))
                diff+=match
                passed+=int(match==0)
            del original
            print('matched full-resolution blocks',t+1,passed,'mismatched voxels',diff,flush=True)
            assert diff==0 and passed==15
            exact.append(passed)
    assert count.sum()==N*256*256
    result=dict(**a,exact_label_matches=exact,complete_cases=sum(exact),full_voxels=int(count.sum()),
                training_voxels_by_channel=count.tolist(),train_slices=N)
    save('state/checked.json',result)
    return result

def load_training():
    a=read('state/checked.json')
    assert a['exact_label_matches']==[15,15,15] and a['train_slices']==N
    images=torch.empty((N,1,256,256),dtype=torch.float32,device='cuda')
    target=torch.empty((N,256,256),dtype=torch.uint8,device='cuda')
    with np.load('private/masks.npz',allow_pickle=False) as archive:
        for t,name in enumerate(TASKS):
            with h5py.File(path(name),'r') as f:
                bounds(f)
                arr=f['train_images'][...]
                assert arr.dtype==np.float32 and np.isfinite(arr).all()
                images[t*1500:(t+1)*1500,0].copy_(torch.from_numpy(arr.transpose(2,0,1)))
                del arr
            for i in range(t*15,t*15+15):
                v=archive[f'block_{i:02d}']
                target[100*i:100*i+100].copy_(torch.from_numpy(v))
    assert target.max().item()==7 and target.min().item()==0
    return images,target

if __name__=='__main__':print(check())
