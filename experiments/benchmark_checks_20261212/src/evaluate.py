"""Locked test readout. Each staged model sees every test site, with no further updating."""
from engine import *
from ast import literal_eval
import re
init()
torch.backends.cudnn.allow_tf32=False
torch.backends.cudnn.deterministic=True
mapping={'sgd':'sgd','er':'er','ewc':'ewc_on'}
decision=read('state/source.json')
assert decision['source'] in ('fresh','archived')
for oi in [1,2]+([0] if decision['source']=='fresh' else []):
    for key in mapping:
        for s in range(1,6):
            state=read(f'state/o{oi}_{key}_{s}.json')
            assert state['order']==ORDERS[oi] and len(state['stages'])==6
            assert [q['site'] for q in state['stages']]==[NAMES[i-1] for i in ORDERS[oi]]
            assert all(q['epoch']==150 and all(math.isfinite(x) for x in q['loss']) for q in state['stages'])
payload=[]
for k in range(6):
    x,y,ends=load('domain',k,'test')
    payload.append((x.cuda(),y.cuda(),ends))
assert [len(p[2]) for p in payload]==[3,3,8,4,8,5]

@torch.inference_mode()
def predict(net):
    net.eval()
    out=[]
    for x,y,ends in payload:
        stats=[];finite=torch.tensor(True,device='cuda')
        for a in range(0,len(x),16):
            z=net(x[a:a+16])
            finite.logical_and_(z.isfinite().all())
            stats.append(counts_binary(z.argmax(1),y[a:a+16]))
        assert bool(finite)
        out.append(case_counts(torch.cat(stats),ends))
    return out

def original_trace(row):
    a=np.array(row,dtype=np.float64);tp,p,g,total=a.T
    return float(((2*tp+1e-5)/(p+g+1e-5)+(2*(total-p-g+tp)+1e-5)/(2*total-p-g+1e-5)).mean()*.5)
def reference(k,seed):
    folder=old/'seq-prostate'/mapping[k]
    for file in sorted(folder.glob(f'test_{seed:03d}_2*.log'),reverse=True):
        text=file.read_text(errors='ignore')
        if not all(a in text[:1400] for a in ('n_epochs=150',f'seed={seed},',f'seq-prostate/{mapping[k]}/{seed:03d}')):continue
        lines=re.findall(r'^\s*Results:\s*(\[\[.*\]\])\s*$',text,re.M)
        if not lines:continue
        m=literal_eval(lines[-1])
        if len(m)==6 and all(len(t)==6 for t in m):return m
    raise RuntimeError('no six-by-six archive reference')
for s in range(1,6):
    initial_path=P('private')/f'initial_{s}.json'
    if not initial_path.exists():
        fix(s)
        net=resunet32('mid').cuda()
        save(initial_path,predict(net))
    for oi in [1,2,0]:
        for m in ['sgd','ewc','er']:
            key=f'o{oi}_{m}_{s}'
            dest=P('private')/(key+'.json')
            if dest.exists():
                assert len(read(dest)['stages'])==6
                continue
            archived=oi==0 and decision['source']=='archived'
            result=[];errors=[]
            if archived:ref=reference(m,s)
            fix(s);net=resunet32('mid').cuda()
            for t in range(6):
                path=old/'seq-prostate'/mapping[m]/f'{s:03d}'/f'T{t}_latest.pth' if archived else P('weights')/(key+f'_t{t+1}.pt')
                net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
                finite(net)
                rows=predict(net)
                result.append(rows)
                if archived:
                    errors.extend([abs(original_trace(r)-ref[t][i]) for i,r in enumerate(rows)])
            delta=max(errors,default=0.)
            save(dest,dict(order=ORDERS[oi],method=m,seed=s,source='archive' if archived else 'new',stages=result,
                           legacy_error=delta if archived else None,archive_match=(delta<=.001 if archived else None)))
            log(complete=key,source='old' if archived else 'new',delta=delta,peak=peak())
log(done=True)
