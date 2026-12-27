"""Stream only the selected anonymized panels and one set of complete seven-label volumes privately."""
from pathlib import Path as P
import sys,os,io,json,zipfile
sys.path.insert(0,'src')
from support import *
old=initial
mid=P(os.environ['PREVIOUS_SERIES'])
plan=rd('state/plan.json')
selection=rd(mid/'private/selected.json')
methods=plan['methods']
tags=['D11','D21','D31','D41','D51','D61','CL1','C1','CV1','O11','O22','O31','O41']
stage={'D':6,'C':3,'O':4}
def locate(j,k,t,d):
 if (j=='D' and k in ['gem','gpm'] and d!=3) or (j=='O' and k=='der'):base=run
 elif j=='D' and d!=3:base=mid
 else:base=old
 return base/'private'/f'{j}_{k}_{t}_{d}'
def stream():
 assert all(x==0 for x in rd('state/exit_1.json')['rc'].values())
 assert len({selection[k]['case'] for k in tags if k[0]=='C'})==1
 rows={};stats=[];seen={};volume={};layers={}
 target=io.BytesIO()
 with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_STORED)as z:
  for j in 'DCO':
   for d in range({'D':6,'C':1,'O':4}[j]):
    group=[k for k in tags if selection[k]['group']==j and selection[k]['site']==d]
    assert group
    _,truth,ends=read_test(j,d,False)
    v=selection[group[0]]['case']
    lo,hi=([0]+ends)[v],ends[v]
    if j=='C':
     assert hi-lo==150
     volume['reference']=truth[lo:hi].copy()
     assert all((volume['reference']==l).any() for l in range(1,8))
    for tag in group:
     rec=selection[tag]
     assert rec['case']==v and rec['absolute']==lo+rec['plane'] and rec['seed']==plan['seeds'][j]
     with np.load(mid/'private'/('plane-'+tag+'.npz'),allow_pickle=False) as p:
      layers[tag]={'image':p['image'],'reference':p['reference']}
     assert np.array_equal(truth[rec['absolute']],layers[tag]['reference'])
     rows[tag]={k:rec[k] for k in ('key','group','site','example','labels')}
     rows[tag]['methods']=methods[j]
    for method in methods[j]:
     stemfile=locate(j,method,stage[j],d)
     t=rd(stemfile.with_suffix('.json'))
     assert t['passed'] and t['seed']==plan['seeds'][j] and t['stage']==stage[j] and t['method']==method and t['group']==j and t['dataset']==d
     assert t['max_error_pp']<=1e-7
     with np.load(stemfile.with_suffix('.npz'),allow_pickle=False)as pp:
      pred=pp['pred'][lo:hi].copy()
     assert pred.dtype==np.uint8 and pred.shape==(hi-lo,256,256)
     classes=list(range(1,8)) if j=='C' else [1]
     assert pred.max()<=max(classes)
     assert np.array_equal(counts(pred,truth[lo:hi],[hi-lo],classes)[0],np.array(t['volumes'][v]))
     if j=='C':volume[method]=pred
     for tag in group:
      rec=selection[tag];plane=pred[rec['plane']]
      if method in rec['methods']:
       with np.load(mid/'private'/('plane-'+tag+'.npz'),allow_pickle=False)as oldfile:
        assert np.array_equal(oldfile[method],plane)
      layers[tag][method]=plane.copy()
     flat={k:t[k]for k in ('group','method','stage','dataset','seed','cases','slices','passed','score','archive','max_error_pp')}
     flat['reused']=stemfile.parent!=run/'private'
     stats.append(flat)
  assert len(stats)==99 and sum(int(not r['reused']) for r in stats)==14
  for tag in tags:
   assert len(layers[tag])==11
   buf=io.BytesIO();np.savez_compressed(buf,**layers[tag]);z.writestr('plane-'+tag+'.npz',buf.getvalue())
  z.writestr('rows.json',json.dumps(rows))
  buf=io.BytesIO();np.savez_compressed(buf,**volume);z.writestr('volumes.npz',buf.getvalue())
  z.writestr('checks.json',json.dumps(stats))
  z.writestr('index.json',json.dumps([selection[k]['plane']for k in ['CL1','C1','CV1']]))
 save('reports/checks.json',stats)
 sys.stdout.buffer.write(target.getvalue())
if __name__=='__main__':stream()
