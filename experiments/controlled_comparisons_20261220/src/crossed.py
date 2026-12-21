"""Paired seed by patient bootstrap for the final seven-class endpoint."""
from pathlib import Path as P
import json, numpy as np
def calculate(folder):
    def load(key,seed):
        obj=json.loads((folder/(key+"_"+str(seed)+".json")).read_text())
        assert obj["split"]=="test" and obj["seed"]==seed and not obj.get("errors")
        w=obj["whole"]
        z=np.asarray(w["cases"],dtype=float)
        assert z.shape==(9,8,3) and (z[:,1:,2]>0).all()
        assert (z[:,:,0]<=z[:,:,1:].min(axis=-1)).all()
        v=200*z[:,1:,0]/z[:,1:,1:].sum(axis=2)
        assert abs(v.mean()-w["fg"])<1e-6
        return v.mean(axis=1),z[:,:,2]
    delta=[]; ref=None
    for seed in range(1,6):
        a,ra=load('extra_clip_cis',seed)
        b,rb=load('extra_conuseg',seed)
        if ref is None:ref=ra
        assert np.array_equal(ra,rb) and np.array_equal(ra,ref)
        assert len(np.unique(ra,axis=0))==9
        delta.append(a-b)
    d=np.asarray(delta)
    rng=np.random.default_rng(20261213)
    w=rng.multinomial(5,[1/5]*5,20000)/5
    v=rng.multinomial(9,[1/9]*9,20000)/9
    def ci(x):return np.percentile(x,[2.5,97.5]).tolist()
    return dict(endpoint='FG-7, percentage points',contrast='CLIP-CIS minus CoNuSeg',n=9,seeds=5,
                patient_alignment='same ordered ground-truth counts across all eight labels, 9 distinct signatures',
                replicates=20000,rng_seed=20261213,delta_by_seed=d.mean(1).tolist(),estimate=d.mean(),
                seed_only=ci(w@d.mean(axis=1)),seed_by_case=ci(np.einsum('ij,jk,ik->i',w,d,v)))
if __name__=='__main__':
    print(json.dumps(calculate(P.cwd().parent/'20261213_01/private'),allow_nan=False))
