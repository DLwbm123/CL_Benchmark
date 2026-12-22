import csv,json,statistics as st
from pathlib import Path
D=Path('results')
v=json.loads((D/'unet_validation.json').read_text())
new=[r for r in csv.DictReader((D/'development.csv').open()) if r['selected']=='True']
assert len(new)==2
out=[]
for row in new:
    old=[z for z in v if z['method']==row['method'].lower()]
    assert all(z['patients']==11 for z in old)
    assert sorted(z['seed'] for z in old)==[41,43,47,53,59]
    vals=[z['final'] for z in old]
    score=float(row['final'])
    out.append(dict(method=row['method'],val_patients=11,unet_seeds=5,unet_mean=st.mean(vals),unet_sample_sd=st.stdev(vals),
                    resunet_dev_seed=int(row['seed']),resunet_dev=score,unet_minus_resunet=st.mean(vals)-score))
with (D/'validation_backbones.csv').open('w',newline='') as h:
    dest=csv.DictWriter(h,fieldnames=list(out[0]));dest.writeheader();dest.writerows(out)
print(out)