import numpy as np,statistics as st
from pathlib import Path as P
import json,os,subprocess as sp,re
from mapping import SHORT
from core import save,read
def diag(rows):
    d=[]
    for t,j in [(0,0),(1,0),(1,1),(2,0),(2,1),(2,2)]:
        scores=[]
        for x in rows:
            v=np.array(x['stages'][t][j]['cases'])
            tp,pr,gt=(v[:,1:,k] for k in range(3))
            bg=np.array([2*v[a,0,2]/(v[a,0,2]+v[a,:,2].sum())/v.shape[1] for a in range(9)])
            scores.append([x['stages'][t][j]['dice'],100*(2*tp/(pr+gt)).mean(),100*pr.sum()/gt.sum(),100*bg.mean(),100*tp.sum()/gt.sum(), (pr==0).mean()*100])
        d.append(np.array(scores))
    d=np.array(d)
    stack=np.stack([x['whole']['cases'] for x in rows])
    tp,pr,gt=(stack[:,:,1:,k] for k in range(3))
    whole=200*tp/(pr+gt)
    per=whole.mean(1)
    s4=list(np.array([x['whole']['wcd'] for x in rows]))
    return dict(n=len(rows),means=d.mean(1).tolist(),per_seed=d[:,:,0].T.tolist(),fg_per_seed=d[:,:,1].T.tolist(),sd=d.std(1,ddof=1).tolist() if len(rows)>1 else None,
                whole_fg=per.mean(0).tolist(),topline=per.mean(),whole_old=per[:,:5].mean(),whole_new=per[:,5:].mean(),whole_old_each=per[:,:5].mean(1).tolist(),
                old_nonempty=int((pr[:,:,:5]>0).sum()),whole_old_intersection=int(tp[:,:,:5].sum()),whole_new_intersection=int(tp[:,:,5:].sum()),whole_new_each=per[:,5:].mean(1).tolist(),old_predicted=int(pr[:,:,:5].sum()),old_truth=int(gt[:,:,:5].sum()),active_overlaps=int((tp[:,:,:5]>0).sum()),wcd=st.mean(s4))

def main():
    result={}
    for key in SHORT:
        if key.startswith('native_'):continue
        items=[]
        for i in ([0] if key.endswith('_unnumbered') else range(1,6)):
            dest=P(f'private/{key}_{i}.json')
            if not dest.is_file():continue
            rec=read(dest)
            assert rec['group']==key and rec['split']=='test'
            if rec['whole'] and all(rec['stages']):items.append(rec)
        if not items:continue
        q=diag(items)
        q['seeds']=[r['seed'] for r in items]
        result[key]=q
        print(key,len(items),'old',round(q['whole_old'],4),'new',round(q['whole_new'],3),
              'pos',q['active_overlaps'],'pred',q['old_nonempty'],
              'task_fg',np.round([q['means'][j][1] for j in (3,4)],2))
    save('state/diagnosis.json',result)
if __name__=='__main__':main()
