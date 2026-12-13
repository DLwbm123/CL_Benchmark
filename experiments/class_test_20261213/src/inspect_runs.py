"""Audit available checkpoint structures and effective updates without loading any patient data."""
import os, json, re, torch, subprocess as sp
from pathlib import Path as P
from core import archive,save,validate_sd
from evaluate import header,roster

def log_headers(folder,slot):
    logs=[]
    for p in sorted(folder.glob('train_'+slot+'_*.log')):
        with p.open('rb') as f:
            head=f.read(2200).decode(errors='ignore')
            f.seek(max(0,p.stat().st_size-5600))
            tail=f.read().decode(errors='ignore')
        conf=dict(re.findall(r'(?<!\w)(\w+)=([^,)\n]+)',head))
        if conf.get('name','').strip("'\"")!=slot or conf.get('model','').strip("'\"")!=folder.name:continue
        hdr={k:conf.get(k,'').strip("'\"") for k in ('seed','batch_size','mib','lr','buffer_size','minibatch_size','n_epochs','multihead','baseline_size','pseudo_label','threshold','example_bsz','lr_decay_epoch','lr_decay_rate','gss_minibatch_size','alj_nepochs')}
        hdr.update(complete='End task 3' in tail or 'End final evaluation' in tail,nan=bool(re.search(r'loss:\s*(?:nan|[-+]?inf)\b',tail,re.I)))
        logs.append(hdr)
    return logs
def run():
    torch.set_num_threads(2)
    index={(n,f):(g,s) for g,n,s,f in roster() if g!='lwf_repaired'}
    output=[]
    for p in sorted(archive.glob('*/*')):
        if not p.is_dir() or not list(p.glob('T*_latest.pth')):continue
        name,slot=p.parent.name,p.name
        group,seed=index.get((name,slot),('other',None))
        logs=log_headers(p.parent,slot)
        counts=[];heads=[];is_finite=[]
        for t in range(3):
            f=p/('T'+str(t)+'_latest.pth')
            if not f.is_file():
                counts.append(None);heads.append(None);is_finite.append(None);continue
            sd=torch.load(f,map_location='cpu',weights_only=True)
            counts.append(int(sd['bn1.num_batches_tracked']) if 'bn1.num_batches_tracked' in sd else None)
            heads.append(sum(q.startswith('last.') and q.endswith('weight') for q in sd))
            try: validate_sd(sd);is_finite.append(True)
            except FloatingPointError:is_finite.append(False)
            del sd
        row=dict(method=name,slot=slot,group=group,seed=seed,counts=counts,heads=heads,finite=is_finite,logs=logs)
        output.append(row)
        if seed==1 or name=='gpm':print(group,slot,counts,len(logs),'complete',sum(r['complete'] for r in logs))
    save('state/headers.json',output)
if __name__=='__main__':run()
