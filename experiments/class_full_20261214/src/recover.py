"""Reconstruct full training supervision in the benchmark block order, with no identifiers in the archive."""
import io, json, os, zipfile, math
from pathlib import Path
import nibabel as nib
import numpy as np

TASKS=('myo_lv_la','ra_rv','ao_pa')
CODES=(205,420,500,550,600,820,850)

def cohorts(mapping):
    rows=mapping['benchmark']
    groups={'train':[],'val':[]}
    test=[]
    samples=[]
    for task in (*TASKS,'whole_heart_test'):
        parts=rows[task]
        for key in (('test',) if task=='whole_heart_test' else ('train','val','test')):
            items=parts[key]
            assert len(items)==dict(train=15,val=2,test=9)[key]
            assert all(r['block']==i for i,r in enumerate(items))
            assert all(r['dice']>=.99999 and r['dice']-r['second_dice']>.03 for r in items)
            samples.extend(items)
            ids=[r['ct_id'] for r in items]
            assert len(ids)==len(set(ids))
            if key=='test':
                if not test:test=ids
                assert test==ids
            else:groups[key].extend(ids)
    pools=[set(groups['train']),set(groups['val']),set(test)]
    assert [len(g) for g in pools]==[45,6,9] and len(samples)==87
    assert len(set.union(*pools))==60 and set.union(*pools)==set(mapping['raw_label_codes'])
    assert all(set(codes)<={0,*CODES,822} and set(CODES)<=set(codes)
               for codes in mapping['raw_label_codes'].values())
    return groups['train'],dict(patients=[45,6,9],train_tasks=[15]*3,split_intersections=[0,0,0],
          test_order_matches=True,matched_blocks=len(samples),minimum_dice=min(r['dice'] for r in samples),
          minimum_margin=min(r['dice']-r['second_dice'] for r in samples))

def grid(img,spacing):
    # Use the generator's rescale call to preserve rounding at exact nearest-neighbour ties.
    from skimage.transform import rescale
    volume=rescale(img.astype(np.float64),(spacing[0],spacing[0],spacing[-1]),
                   order=0,anti_aliasing=False)
    target=(256,256,100)
    pad=[]
    for old,new in zip(volume.shape,target):
        extra=max(0,new-old)
        pad.append((extra//2,extra-extra//2))
    padded=np.pad(volume,pad,mode='constant',constant_values=0)
    idx=tuple(slice(n//2-k//2,n//2+k//2) for n,k in zip(padded.shape,target))
    return padded[idx]

def prepare(raw,manifest,dest):
    order,audit=cohorts(json.loads(Path(manifest).read_text()))
    lut=np.zeros(max(CODES)+1,dtype=np.uint8)
    lut[list(CODES)]=np.arange(1,8)
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=2) as archive:
        for i,key in enumerate(order):
            path=Path(raw)/('ct_'+key+'_label.nii.gz')
            assert path.is_file() and path.resolve().parent==Path(raw).resolve()
            f=nib.load(path)
            arr=grid(np.asarray(f.dataobj),f.header.get_zooms())
            assert np.isfinite(arr).all() and set(np.unique(arr))<={0,*CODES,822}
            labels=lut[arr.astype(np.int32)]
            assert labels.shape==(256,256,100) and (np.bincount(labels.ravel(),minlength=8)>0).all()
            stream=io.BytesIO()
            np.save(stream,np.ascontiguousarray(labels.transpose(2,0,1)),allow_pickle=False)
            archive.writestr(f'block_{i:02d}.npy',stream.getvalue())
            if (i+1)%5==0:print('restored training volumes',i+1,flush=True)
    import skimage
    audit['rescale_version']=skimage.__version__
    audit['full_blocks']=len(order)
    audit['code_order']=list(CODES)
    return audit
if __name__=='__main__':
    os.umask(0o077)
    out=Path(os.environ['WORK_DIR'])
    audit=prepare(os.environ['RAW_DIR'],os.environ['COHORT_FILE'],out/'private/masks.npz')
    (out/'state/cohort.json').write_text(json.dumps(audit,allow_nan=False)+'\n')
