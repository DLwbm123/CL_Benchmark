"""Additional diagnostic paths. These never enter the fixed comparison."""
import traceback
import core
from core import *
from models.gpm import Gpm
from models.utils.continual_model import ContinualModel
from evaluate import header
def wrapper(name,t,sd,multihead):
    args=Namespace(model=name,multihead=multihead,baseline_size='mid',GPU_ids='0',inputsize=256,
                   lr=.008,lr_decay_rate=.5,lr_decay_epoch=80)
    net=SequentialMMWHS.get_backbone(args)
    net.load_state_dict(sd,strict=True)
    cls=Gpm if name=='gpm' else ContinualModel
    model=cls(net,None,args,None)
    model.current_task=t
    return model.cuda().eval()
def execute(key,method,slot,payload):
    seed_all(1)
    root=archive/method
    out=dict(group=key,method=method,slot=slot,split='test',config=header(root,slot),stages=[],whole=None,errors={},multihead=None)
    for t in range(3):
        item=None
        try:
            sd=torch.load(root/slot/f'T{t}_latest.pth',map_location='cpu',weights_only=True)
            validate_sd(sd)
            multi='last.0.weight' in sd
            assert out['multihead'] in (None,multi)
            out['multihead']=multi
            model=wrapper(method,t,sd,multi)
            core.B=1 if key=='one_image' else 12
            item=[score(model,method,j,payload) for j in range(t+1)]
            if t==2:
                model.WHS=True;model.current_task=3
                if multi:core.B=1
                out['whole']=score(model,method,3,payload)
            del model,sd
        except (FileNotFoundError,FloatingPointError) as exc:
            out['errors'][str(t)]=type(exc).__name__
        finally:core.B=12
        out['stages'].append(item)
    return out
def main():
    init()
    hh=read('state/headers.json')
    extra=[(q['method'],q['slot']) for q in hh if q['group']=='other']
    assert len(extra)==22 and ('gpm','test') in extra
    extra.sort(key=lambda q:(q[0]!='gpm',q))
    table=[]
    payload=inputs()
    rows=[('one_image','gpm','001')]+[('spare_'+m+'_'+s,m,s) for m,s in extra]
    for name,m,s in rows:
        f=P('private')/(name+'.json')
        if f.exists():out=read(f)
        else:
            out=execute(name,m,s,payload)
            save(f,out)
        row=reduced(out)
        if name=='one_image':
            ref=read('summary/gpm_1.json')
            row['max_diff']=max(abs(row['d'][t][j]-ref['d'][t][j]) for t in range(3) for j in range(t+1))
            row['wcd_diff']=row['wcd']-ref['wcd']
            row['fg_diff']=row['fg']-ref['fg']
            assert max(row['max_diff'],abs(row['wcd_diff']),abs(row['fg_diff']))<.05
        if out['whole']:
            z=np.asarray(out['whole']['cases'])[:,1:]
            fg=200*z[:,:,0]/z[:,:,1:].sum(2)
            row.update(old=float(fg[:,:5].mean()),new=float(fg[:,5:].mean()))
        table.append(row)
        save('state/spares.json',table)
        emit(n=len(table),total=len(rows),which=name,errors=row['errors'],A=np.mean(row['d'][-1]) if row['d'][-1] else None,gap=row.get('max_diff'))
    emit(complete=True)
if __name__=='__main__': main()
