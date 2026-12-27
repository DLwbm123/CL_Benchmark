"""Final-task inference audit and two different test cases per target."""
from pathlib import Path as P
import sys,os,json
sys.path.insert(0,str(P.cwd()/'src'))
from plan import *
from support import *
def verify():
 all_scans=[]
 for j in 'DCO':
  for d in sites[j]:
   for k in methods[j]:
    q=stem(j,k,times[j],d)
    src=rd(q.with_suffix('.json'))
    assert q.with_suffix('.npz').is_file()
    assert [src['group'],src['method'],src['stage'],src['dataset'],src['seed']]==[j,k,times[j],d,rd('state/plan.json')['seeds'][j]]
    assert src['passed'] and src['max_error_pp']<=1.e-7
    assert abs(dice(np.array(src['volumes'])).mean()-src['score'])<1e-7
    row={m:z for m,z in src.items() if m!='volumes'}
    row['reused']=q.parent==initial/'private'
    all_scans.append(row)
 assert len(all_scans)==73
 new=[z for z in all_scans if not z['reused']]
 assert len(new)==35 and all(r['group']=='D' and r['dataset']!=3 for r in new)
 save('reports/aggregate.json',all_scans)
 result={}
 for name,items in [('all',all_scans),('new',new)]+[(j,[v for v in all_scans if v['group']==j])for j in 'DCO']:
  result[name]=dict(comparisons=len(items),slice_predictions=sum(r['slices'] for r in items),
                   max_error_pp=max(r['max_error_pp'] for r in items))
 print(json.dumps(result),flush=True)
 save('reports/verification.json',result)
def choose(j,d,old):
 t=times[j];keys=methods[j]
 ydata=read_test(j,d,False);_,gt,ends=ydata
 assert len(ends)>=2
 scores=np.stack([dice(np.array(rd(stem(j,k,t,d).with_suffix('.json'))['volumes']))for k in keys],axis=1)
 assert scores.shape==(len(ends),len(keys),7 if j=='C' else 1)
 case_vectors=scores.mean(2)
 err=np.mean((case_vectors-case_vectors.mean(0))**2,axis=1)
 order=np.argsort(err,kind='stable').tolist()
 if j=='C':planes=[('CL',[1,2,3]),('C',[4,5]),('CV',[6,7])]
 elif j=='O':planes=[(f'O{d+1}',[1])]
 else:planes=[(f'D{d+1}',[1])]
 prior_key='D' if j=='D' and d==3 else planes[0][0]
 first=old[prior_key]['case'] if prior_key in old else order[0]
 picks=[first,next(p for p in order if p!=first)]
 assert len(set(picks))==2
 packed={}
 for k in keys:
  with np.load(stem(j,k,t,d).with_suffix('.npz'),allow_pickle=False)as m:
   masks=m['pred']
   assert masks.shape==gt.shape and masks.dtype==np.uint8
   for ix,pat in enumerate(picks):
    lo,hi=([0]+ends)[pat],ends[pat]
    packed.setdefault(ix,{})[k]=masks[lo:hi].copy()
   del masks
 out={}
 for key,labels in planes:
  earlier='D' if key=='D4' else key
  for ix,pat in enumerate(picks):
   lo,hi=([0]+ends)[pat],ends[pat]
   y=gt[lo:hi];idx=np.array(labels)-1
   n=np.stack([(y==l).sum((1,2))for l in labels],axis=1)
   assert min(n.max(0))>0
   rel=(n/n.max(0)).min(1)
   valid=rel>=.5 if max(rel)>=.5 else rel==rel.max()
   scores2=[]
   for m,k in enumerate(keys):
    volumes=counts(packed[ix][k],y,list(range(1,len(y)+1)),labels)
    np.testing.assert_allclose(dice(volumes.sum(0)),scores[pat,m,idx],rtol=0,atol=1e-7)
    scores2.append(dice(volumes).mean(1))
   two=np.stack(scores2,axis=1)
   patient=scores[pat][:,idx].mean(1)
   gap=((two-patient)**2).mean(1)
   hold=(ix==0 and earlier in old)
   if hold:
    previous=old[earlier]
    assert (previous['case'],previous['j'],previous['d'],previous['seed'])==(pat,j,d,rd('state/plan.json')['seeds'][j])
    z=previous['plane']
    assert previous['absolute']==z+lo
   else:z=int(np.argmin(np.where(valid,gap,np.inf)))
   assert valid[z] and min(n[z])>0
   with h5py.File(source_data(j,d),'r') as vol:x=vol['test_images'][:,:,lo+z].astype(np.float32)
   assert np.isfinite(x).all()
   pack=dict(image=x,reference=y[z],**{k:packed[ix][k][z]for k in keys})
   assert all(v.shape==(256,256)for v in pack.values())
   tag=key+str(ix+1)
   np.savez_compressed(run/'private'/f'plane-{tag}.npz',**pack)
   out[tag]=dict(key=key,group=j,site=d,example=ix+1,case=pat,plane=z,seed=rd('state/plan.json')['seeds'][j],
                 absolute=lo+z,retained=hold,labels=labels,min_area_ratio=float(rel[z]),methods=keys,
                 volume=patient.tolist(),plane_dice=two[z].tolist())
 return out
def prepare():
 old=rd(initial/'private/sampling.json')
 out={}
 for j in 'DCO':
  for d in sites[j]:out.update(choose(j,d,old))
 assert len(out)==26 and sum(row['retained']for row in out.values())==8
 for b in [1,2]:assert len({out[k+str(b)]['case'] for k in ('C','CL','CV')})==1
 save('private/selected.json',out)
 print('images',len(out),'kept',sum(x['retained']for x in out.values()),'min_area_ratio',min(x['min_area_ratio']for x in out.values()),flush=True)
if __name__=='__main__':
 verify()
 prepare()
