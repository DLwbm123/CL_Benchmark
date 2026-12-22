import csv,json
from pathlib import Path
D=Path('results')
s=json.loads(Path('state/locked.json').read_text())
records=[]
for key in ['ted','cauaug']:
    m=s['decisions'][key]
    assert sorted(m['seed17'])==['A','B','C'] and not m['seed23']
    scores=m['seed17']
    floor=max(65,scores['A']['slice']['acquisition']-5)
    assert abs(m['floor']-floor)<1.e-9
    order=sorted([i for i,r in scores.items() if r['slice']['acquisition']>=floor],key=lambda i:(-scores[i]['slice']['final'],i))
    assert order==m['rank'] and s['selected'][key]==scores[order[0]]['config']
    assert len(order)>1 and scores[order[0]]['slice']['final']-scores[order[1]]['slice']['final']>=3
    for uid,r in scores.items():
        z=r['slice']
        records.append(dict(method={'ted':'TED','cauaug':'CauAug'}[key],seed=r['seed'],candidate=uid,
                        lr_after_first=r['config']['lr'],distillation=r['config']['lam'],
                        acquisition=z['acquisition'],final=z['final'],BWTR=z['BWTR'],old5=z['old5'],old6=z['old6'],
                        last_change=z['old6']-z['old5'],fixed_bn_final=r['frozen']['final'],
                        acquisition_threshold=floor,acquisition_pass=uid in order,prior_validation=m['cut'],selected=uid==order[0]))
with (D/'development.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(records[0]))
    w.writeheader();w.writerows(records)
out=dict(finalized=s['finalized'],seeds=s['seeds'],selected=s['selected'],created_utc=s['created'],
         use='prospective validation choices only',ranking={a:b['rank'] for a,b in s['decisions'].items()})
(D/'choices.json').write_text(json.dumps(out,indent=2)+'\n')
print([(r['method'],r['candidate'],round(r['final'],2),r['selected']) for r in records])
