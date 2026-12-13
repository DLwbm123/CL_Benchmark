"""Separate re-read of the available supplementary Class-CL methods, with original metadata."""
from core import *
from importlib import import_module
from ast import literal_eval
import re, traceback
names={'cit':'Cit','clip_cis':'ClipCis','conuseg':'Conuseg','ewf':'Ewf','ldka':'Ldka','lgkd':'Lgkd','nest':'Nest','pcdd':'Pcdd','rebac':'Rebac'}
def where(n,i):
    return e/(f'20261102_conuseg_s{i}' if n=='conuseg' else f'20261026/runs/{n}_s{i}')
def load_med(n,i,t,cpu=False):
    here=where(n,i)
    path=here/'checkpoints'/f'T{t}_latest.pth'
    if not path.is_file():raise FileNotFoundError('missing stage')
    z=torch.load(path,weights_only=True,map_location='cpu')
    assert z['method']==n and z['format']=='medical-cl-v1'
    settings=dict(z['config'])
    assert settings['model']==n and settings['seed']==i and settings['dataset']=='seq-mmwhs'
    assert settings['n_epochs']==150 and not settings['multihead']
    settings.update(GPU_ids='0',test_only=True)
    if n=='clip_cis':settings['clip_embeddings']=str(e/'20261026/inputs/class_text.pt')
    module=import_module('models.'+n)
    # A few older checkpoints predate the gradient guard configuration field.
    # Fill training-only parser defaults for construction without changing inference.
    defaults={a.dest:a.default for a in module.get_parser()._actions if a.dest not in settings}
    if n=='lgkd' and 'lgkd_grad_clip' not in settings:defaults['lgkd_grad_clip']=0.
    args=Namespace(**dict(defaults,**settings))
    model=getattr(module,names[n])(SequentialMMWHS.get_backbone(args),SequentialMMWHS.get_loss(),args,None)
    sd=z['model']
    validate_sd(sd)
    model.load_state_dict(sd,strict=True)
    assert not model.task_open and model.current_task==t+1
    model.eval()
    if not cpu:model.cuda()
    return model
def prior(folder):
    p=folder/'test.log'
    if not p.exists():return None
    lines=p.read_text(errors='replace')
    found=re.findall(r'^\s*Results:\s*(\[\[.*\]\])\s*$',lines,re.M)
    wc=re.findall(r'^\s*Dice for WHS:\s*([-+0-9.eE]+)\s*$',lines,re.M)
    if not found:return None
    d=literal_eval(found[-1])
    if len(d)!=3:return None
    return dict(d=[[100*v for v in row[:t+1]] for t,row in enumerate(d)],wcd=100*float(wc[-1]) if wc else None)
def run(n,i,payload):
    tag='extra_'+n
    out=dict(group=tag,method=n,seed=i,split='test',slot=str(i),config={'seed':str(i),'n_epochs':'150','origin':'extra'},stages=[],whole=None,errors={},parameters=[],prior=prior(where(n,i)))
    seed_all(i)
    for t in range(3):
        model=None;stage=None;params=None
        try:
            model=load_med(n,i,t)
            params=sum(p.numel() for p in model.net.parameters())
            stage=[score(model,n,k,payload) for k in range(t+1)]
            if t==2:
                model.WHS=True
                out['whole']=score(model,n,3,payload)
        except Exception as err:
            out['errors'][str(t)]=type(err).__name__
            traceback.print_exc()
            if isinstance(err,torch.cuda.OutOfMemoryError): raise
        finally:del model
        out['stages'].append(stage);out['parameters'].append(params)
    return out
def run_all():
    init()
    payload=inputs()
    for k,n in enumerate(names):
        for i in range(1,6):
            path=P('private')/f'extra_{n}_{i}.json'
            if path.exists() and not read(path)['errors']:continue
            row=run(n,i,payload)
            save(path,row)
            save(P('summary')/path.name,reduced(row))
            emit(n=5*k+i,total=len(names)*5,method=n,seed=i,errors=row['errors'],peak_mb=int(torch.cuda.max_memory_reserved()/2**20))
    emit(complete=True)
if __name__=='__main__':run_all()
