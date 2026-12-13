"""CPU integrity checks on the pre-selected historical anomaly subset."""
import re,os,sys,json,math,torch
from pathlib import Path as P
from torch.nn import functional as F
torch.set_num_threads(2)
root=P(os.environ['ROOT_PATH']).parent/'results'
assert not os.environ.get('CUDA_VISIBLE_DEVICES')
paths={'seq-mmwhs':['lwf','sgd','joint','dan','mib','er'],'seq-taskincre':['lwf','gss','der','joint','dan'],'seq-prostate':['lwf','gpm','gem','dan','sgd','er','ewc_on']}
N={'seq-mmwhs':3,'seq-taskincre':4,'seq-prostate':6}
rows=[]
for setting,names in paths.items():
    for method in names:
        folder=root/setting/method
        for variant in (['regular','ml'] if (setting,method)==('seq-mmwhs','er') else ['regular']):
            for seed in range(1,6):
                tag=('ml-' if variant=='ml' else '')+f'{seed:03d}'
                d=folder/tag
                record=[]
                for j in range(N[setting]):
                    file=d/f'T{j}_latest.pth'
                    if not file.is_file():
                        record.append(dict(stage=j+1,available=False))
                        continue
                    try:
                        sd=torch.load(file,weights_only=True,map_location='cpu')
                        bad=[key for key,z in sd.items() if not torch.isfinite(z).all()]
                        record.append(dict(stage=j+1,available=True,finite=not bad,bad=len(bad),entries=len(sd)))
                    except Exception as ex:
                        record.append(dict(stage=j+1,available=True,finite=False,error=type(ex).__name__))
                log=sorted(folder.glob('train_'+tag+'_2*.log'))
                h=log[-1].open(errors='ignore').read(2200) if log else ''
                flags={k:(match.group(1).strip("'") if (match:=re.search(r'(?<!\w)'+k+r'=([^,)]+)',h)) else None) for k in ['seed','mib','n_epochs','alpha','softmax_temp','wd_reg','e_lambda','gamma','multihead','lr','batch_size','buffer_size','minibatch_size']}
                rows.append(dict(setting=setting,method=method,tag=variant,seed=seed,flags=flags,records=record))
# Check the algebraic identity against an elementwise temperature transform.
def check(vals):
    a=torch.tensor([[1.,-1.]],dtype=torch.float32)
    b=torch.tensor([vals],requires_grad=True)
    def soft(x):
        y=F.softmax(x,dim=1).sqrt()
        return y/y.sum(1,keepdim=True)
    old=-(soft(a)*soft(b).log()).sum()
    grad=torch.autograd.grad(old,b)[0]
    new=-(F.softmax(a/2,1)*F.log_softmax(b/2,1)).sum()
    g=torch.autograd.grad(new,b)[0]
    valid=bool(old.isfinite() and grad.isfinite().all())
    return dict(original_finite=valid,stable_finite=bool(new.isfinite() and g.isfinite().all()),
                difference=abs(old.item()-new.item()) if valid else None,
                gradient_difference=(grad-g).abs().max().item() if valid else None)
sanity=[check([3.,-3.]),check([120.,-120.])]
assert sanity[0]['difference']<1e-6 and sanity[0]['gradient_difference']<1e-6 and not sanity[1]['original_finite'] and sanity[1]['stable_finite']
p=P('summary/finite.json')
part=p.with_suffix('.tmp');part.write_text(json.dumps(dict(rows=rows,identity=sanity),allow_nan=False));part.replace(p)
print('OK',len(rows),sum(len(r['records']) for r in rows))
