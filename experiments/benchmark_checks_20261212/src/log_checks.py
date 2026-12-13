"""Historical evidence only. Do not pick a preferred score from repeated test records."""
from pathlib import Path
from ast import literal_eval
import math, os, json, re, statistics
root=Path(os.environ['ROOT_PATH']).parent/'results'
finite=json.loads(Path('summary/finite.json').read_text())['rows']
def flag(head,key):
    m=re.search(r'(?<!\w)'+key+r'=([^,)]+)',head)
    return m.group(1).strip("'\"") if m else None

def match(test,setting,method,name,n):
    s=test.read_text(errors='replace')
    h='\n'.join(s.splitlines()[:4])
    if flag(h,'model')!=method or not (flag(h,'pretrain') or '').rstrip('/').endswith('/'.join([setting,method,name])):return
    if flag(h,'n_epochs')!='150' or flag(h,'baseline_size')!='mid' or flag(h,'order') not in (None,'None'):return
    v=re.findall(r'^\s*Results:\s*(\[\[.*\]\])\s*$',s,re.M)
    if not v:return
    try:mat=literal_eval(v[-1])
    except (ValueError,SyntaxError):return
    if len(mat)!=n or any(len(r)!=n or any(not math.isfinite(v) or not 0<=v<=1.000001 for v in r) for r in mat):return
    whs=re.findall(r'^\s*Dice for WHS:\s*([-+0-9.eE]+)\s*$',s,re.M)
    return {'A':100*statistics.mean(mat[-1]),'WCD':float(whs[-1])*100 if whs else None,
            'seed_matches':flag(h,'seed')==str(int(name.split('-')[-1]))}
def trace(f):
    s=f.read_text(errors='replace')
    h=s[:1800]
    pattern=r'Task (\d+) \| epoch (\d+):[^\n]*loss:\s*(nan|[-+]?inf)\b'
    marks=re.findall(pattern,s,re.I)
    observed=re.findall(r'Task (\d+) \| epoch (\d+):',s)
    return dict(nan_or_inf_log_lines=len(marks),
                first_failure=[int(x) for x in marks[0][:2]] if marks else None,
                last_training_line=[int(x) for x in observed[-1]] if observed else None,
                completed=bool('End final evaluation' in s or 'End task 4' in s),epochs=flag(h,'n_epochs'))

rows=[]
for row in finite:
    key,method,variant,seed=[row[k] for k in ('setting','method','tag','seed')]
    if key=='seq-prostate':continue
    folder=root/key/method
    name=('ml-' if variant=='ml' else '')+f'{seed:03d}'
    records=[r for p in sorted(folder.glob('test_'+name+'_2*.log')) if (r:=match(p,key,method,name,len(row['records'])))]
    x=dict(setting=key,method=method,variant=variant,seed=seed,complete_test_logs=len(records),
           test_seed_mismatches=sum(not r['seed_matches'] for r in records))
    for k in ('A','WCD'):
        y=[r[k] for r in records if r[k] is not None]
        if y:x[k]=dict(low=min(y),high=max(y),latest=y[-1],n_logs=len(y))
    if method=='lwf':
        x['trace']=trace(sorted(folder.glob('train_'+name+'_2*.log'))[-1])
    rows.append(x)
dest=Path('summary/log_checks.json')
dest.write_text(json.dumps(dict(rows=rows),allow_nan=False)+'\n')
print('PASS',len(rows))
