"""Release only aggregate scores and audit totals. Never export per-case measurements."""
from pathlib import Path as P
import numpy as np
import os,statistics as st,math,json,time
from design import result
def read(p):return json.loads(P(p).read_text())
def save(p,x):
    p=P(p);tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(x,allow_nan=False,indent=1)+'\n')
    tmp.replace(p)
ref=P(os.environ.get('REUSE_PATH',str(P(os.environ['ROOT_PATH'])/'experiments/20261212_four')))
cfg=read('state/schedule.json')
assert cfg['orders']==[list(map(int,t))for t in result]and cfg['seeds']==[1]
previous=read(ref/'summary/ordering_matrices.json')['rows']
initial=read('private/initial.json')
counts=[3,3,8,4,8,5]
def score(site,rows,kind):
    assert len(rows)==counts[site]
    vals=[]
    for a,p,g,n in rows:
        assert min(p,g)>=a>=0 and 0<g<=n and n>=p and p+g-a<=n and n%(256*256)==0
        if kind=='case':vals.append(200*a/(p+g))
        else:vals.append(50*((2*a+1e-5)/(p+g+1e-5)+(2*(n-p-g+a)+1e-5)/(2*n-p-g+1e-5)))
    out=st.mean(vals)
    integer=np.array(rows,dtype=np.int64)
    tp,pr,gt,total=integer.T
    miss=pr+gt-2*tp
    if kind=='case':v=100*(1-miss/(pr+gt))
    else:v=100-50*miss*(1/(pr+gt+1e-5)+1/(2*total-pr-gt+1e-5))
    assert np.max(np.abs(np.array(vals)-v))<1e-9
    return out
data=[];deltas=[];stages=[];maxerr=0.
for j,seq in enumerate(cfg['orders']):
    for method in cfg['methods']:
        key=f'o{j}_{method}_1'
        raw=read(P('private')/(key+'.json'))
        reused=j in cfg['reuse']
        assert raw['order']==seq and raw['method']==method and len(raw['stages'])==6 and raw['seed']==1
        assert (raw['source']=='reuse')==reused
        rec=dict(order=chr(65+j),sequence=seq,method=method,source=raw['source'],seed=1,channels={})
        if reused:
            old=next(q for q in previous if q['sequence']==seq and q['method']==method and q['seed']==1)
        for kind in ('legacy','case'):
            def one(t):return [score(k,v,kind)for k,v in enumerate(t)]
            channel=dict(matrix=[one(row)for row in raw['stages']],initial=one(initial))
            if reused:
                for field in ['matrix','initial']:
                    e0=np.asarray(channel[field])-np.asarray(old['channels'][kind][field])
                    deltas.extend(np.abs(e0).ravel().tolist())
                    assert np.max(np.abs(e0))<.001
            rec['channels'][kind]=channel
        data.append(rec)
        if not reused:
            path=P('state')/(key+'.json')
            for stage in read(path)['stages']:
                stages.append(dict(order=chr(65+j),seed=1,method=method,**{k:stage[k]for k in ['position','slices','epoch','bn','updates','shared_first','duration','peak']}))
assert len(data)==30 and len(stages)==144 and len(deltas)==6*2*42
assert sum(q['shared_first']for q in stages)==8
assert sum(q['updates']for q in stages)==1026000
aggregate=dict(rows=data)
info=dict(finished=time.time(),start=read('state/start.json')['time'],new_sequences=24,reused_sequences=6,
          total_stage_site_cells=len(data)*36,reused_checks=len(deltas),largest_delta_pp=max(deltas),
          fitted_stages=sum(not q['shared_first']for q in stages),logical_stages=len(stages),
          optimizer_steps_executed=sum(q['updates']for q in stages if not q['shared_first']),stages=stages)
save('summary/matrices.json',aggregate)
save('summary/verification.json',info)
print({k:v for k,v in info.items()if k!='stages'})
