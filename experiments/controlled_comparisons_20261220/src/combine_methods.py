"""Combine the two matched CE vs UCE studies by method. Use only the same-method contrasts."""
from pathlib import Path
from statistics import mean,stdev
import csv,json
here=Path(__file__).resolve().parents[1]/'results/class'
def load(file):
    with file.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def combine():
    raw=load(here/'prior.csv')+load(here/'by_seed.csv')
    values={(r['method'],r['current_loss'],int(r['seed'])):r for r in raw}
    assert len(values)==len(raw)==40
    rows=[]
    for m in ['Sequential','Online EWC','SI','ER']:
        for k in ('FG7','Old5','New2','A_Dice','BWTR','RMA'):
            ce,uce=[[float(values[m,t,s][k])for s in range(1,6)]for t in ('CE','UCE')]
            delta=[b-a for a,b in zip(ce,uce)]
            rows.append(dict(method=m,metric=k,CE=mean(ce),CE_sd=stdev(ce),
                    UCE=mean(uce),UCE_sd=stdev(uce),UCE_minus_CE=mean(delta),delta_sd=stdev(delta),
                    UCE_higher=sum(x>0 for x in delta),n=len(delta)))
    with (here/'all_methods.csv').open('w',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)
    return rows
if __name__=='__main__':print(json.dumps(combine()))
