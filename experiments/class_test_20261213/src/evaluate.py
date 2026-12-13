"""Stage-wise inference only. Never select among checkpoints by their scores."""
import re, traceback
from core import *
main=['mib','rma','pnn','gpm','fdr_ml','er_ml','plop','gem_ml','gss_ml','der_ml','derpp_ml','agem_ml',
      'ewc_on','si','sgd','dan','lwf','lwf_repaired','joint']
other=['er','gss','gem','agem','der','derpp','fdr','agem_r','agem_r_ml','hal','hal_ml']
probe=['mer','ewc_on','si','gpm','lwf','sgd']
# A configuration with no numeric seed identifier is never treated as a replicate.
def roster():
    for code in main+other:
        method=code.split('_repaired')[0].removesuffix('_ml')
        for i in range(1,6):
            slot=('ml-' if code.endswith('_ml') else '')+f'{i:03d}'
            yield code,method,i,slot
    for method in probe:
        if (archive/method/'ml').is_dir():yield method+'_unnumbered',method,0,'ml'
def header(folder,slot):
    files=sorted(folder.glob('train_'+slot+'_*.log'))
    for p in reversed(files):
        with p.open('rb') as f:
            head=f.read(4000).decode(errors='ignore')
            f.seek(max(0,p.stat().st_size-5600))
            tail=f.read().decode(errors='ignore')
        conf=dict(re.findall(r'(?<!\w)(\w+)=([^,)\n]+)',head))
        if conf.get('name','').strip("'\"")!=slot or conf.get('model','').strip("'\"")!=folder.name:continue
        hdr={k:conf.get(k,'').strip("'\"") for k in ('seed','model','batch_size','mib','lr','buffer_size','minibatch_size','n_epochs','multihead','baseline_size','pseudo_label')}
        hdr.update(complete='End task 3' in tail or 'End final evaluation' in tail,nan=bool(re.search(r'loss:\s*(?:nan|[-+]?inf)\b',tail,re.I)))
        return hdr
    return {}
def paths(code,method,i,slot):
    for t in range(3):
        if code=='lwf_repaired' and t>0:yield e/'20261212_four'/'weights'/f'stable_class_{i}_t{t+1}.pt'
        else:yield archive/method/slot/f'T{t}_latest.pth'
def run(code,method,i,slot,payload):
    seed_all(i or 1)
    out=dict(group=code,method=method,seed=i or None,slot=slot,split='test',config=header(archive/method,slot),stages=[],errors={},parameters=[],whole=None)
    if code=='lwf_repaired':out['config']={'seed':str(i),'origin':'repair','complete':True}
    for t,path in enumerate(paths(code,method,i,slot)):
        model=sd=None
        stage=None;params=None
        try:
            if not path.is_file():raise FileNotFoundError('missing stage')
            sd=torch.load(path,weights_only=True,map_location='cpu')
            validate_sd(sd)
            model=restore(method,t,sd)
            params=sum(p.numel() for p in model.parameters())
            stage=[score(model,method,j,payload) for j in range(t+1)]
            if t==2:out['whole']=score(model,method,3,payload)
        except Exception as error:
            out['errors'][str(t)]=type(error).__name__
            traceback.print_exc()
            if isinstance(error,torch.cuda.OutOfMemoryError):raise
        finally:del model,sd
        out['stages'].append(stage);out['parameters'].append(params)
    return out
def main_run():
    init()
    rows=list(roster())
    save('state/plan.json',rows)
    payload=inputs()
    failures=0
    for n,(code,method,i,slot) in enumerate(rows,1):
        dest=P('private')/f'{code}_{i}.json'
        if dest.exists():
            row=read(dest)
            assert row['group']==code and row['slot']==slot and row['split']=='test'
            if not row['errors'] or not os.environ.get('RETRY'):continue
            if not any(t for t in row['errors'].values() if t not in ('FloatingPointError','FileNotFoundError')):continue
        row=run(code,method,i,slot,payload)
        save(dest,row)
        save('summary/'+dest.name,reduced(row))
        emit(n=n,total=len(rows),group=code,seed=i,status=row['errors'] or 'ok',peak_mb=int(torch.cuda.max_memory_reserved()/2**20))
        if row['errors'] and any(t not in ('FloatingPointError','FileNotFoundError') for t in row['errors'].values()):
            failures+=1
            if failures>=6:raise RuntimeError('repeated hard error, review loader')
    emit(complete=True,total=len(rows))
if __name__=='__main__':main_run()
