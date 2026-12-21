from common import *
def verify(orig):
 from collections import Counter
 seen={}
 for name in NAMES:
    pairs=[];summaries={}
    with h5py.File(data/'Domain_Prostate'/(name+'.h5')) as f:
     for part in ['train','val','test']:
      ends=(f['patient_info_'+part][:].astype(int)+1).tolist()
      y=f[part+'_labels'][...]
      assert y.shape[:2]==(256,256) and ends[-1]==y.shape[-1] and y.min()>=0 and y.max()<=1
      assert np.all(y*16==np.round(y*16)) and np.min(np.abs(y-.5))>=.0625
      for a,b in zip([0]+ends,ends):
       z=y[:,:,a:b]
       pairs.append((b-a,int((z==1).sum()),int((z>.5).sum()),int(z.sum(dtype=np.float64)*16)))
      summaries[part]=[len(ends),ends[-1],int((y==1).sum()),int((y>.5).sum())]
    hits=[k for k,ref in orig.items() if Counter(tuple(p) for p in ref)==Counter(pairs)]
    print(name,hits,len(set(pairs)),len(pairs))
    assert len(hits)==1 and len(set(pairs))==len(pairs)
    seen[name]=dict(raw=hits[0],split=summaries)
 assert len({d['raw']for d in seen.values()})==6
 save('state/labels_verified.json',seen)
 print('verified',sum(d['split']['train'][0] for d in seen.values()),sum(d['split']['val'][0] for d in seen.values()),sum(d['split']['test'][0] for d in seen.values()))
