"""Regenerate study tables using only the released per-site and per-seed aggregates."""
import csv,json,statistics as st,math
from pathlib import Path as P
D=P(__file__).resolve().parents[1]/'results'
config=json.loads((D.parent/'config.json').read_text())
sites=config['sites']
seeds=config['seeds']
def get(filename):return json.loads((D/filename).read_text())
def split(filename):
    with (D/filename).open() as f:return list(csv.DictReader(f))
def save(filename,rows):
    with (D/filename).open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def checked(row):
    values=row['site_means']
    assert len(values)==6 and all(0<=t<=100 for t in values)
    assert abs(float(row['A_Dice'])-st.mean(values))<1e-8
    return row
def summarize(data,**keys):
    assert len(data)==5 and all(math.isfinite(x) for x in data)
    return dict(**keys,n=5,mean=st.mean(data),sample_sd=st.stdev(data),median=st.median(data),lowest=min(data),highest=max(data))
def main():
    assert config['primary']=='last' and seeds==[1,2,3,4,5]
    records={'earlier':{r['seed']:checked(r) for r in get('earlier.json')},'last':{},'validation':{}}
    history=split('learning.csv')
    rows=[];deltas=[];changes=[]
    for i in seeds:
        trace=sorted((r for r in history if int(r['seed'])==i),key=lambda r:int(r['epoch']))
        assert len(trace)==150
        for j,row in enumerate(trace,1):
            assert int(row['epoch'])==j and int(row['updates'])==284*j
            assert float(row['lr'])==(.008 if j<=80 else .004)
            assert math.isfinite(float(row['loss'])) and 0<=float(row['validation'])<=100
        chosen=int(max(trace,key=lambda row:float(row['validation']))['epoch'])
        a=records['earlier'][i]
        for mode,ep in [('last',150),('validation',chosen)]:
            x=checked(get(f'{i}_{mode}.json'))
            assert x['seed']==i and x['mode']==mode and x['epoch']==ep
            records[mode][i]=x
        p=records['last'][i]
        b=records['validation'][i]
        if chosen==150:assert p['site_means']==b['site_means']
        rows.append(dict(seed=i,earlier=a['A_Dice'],last=p['A_Dice'],validation=b['A_Dice'],selected_epoch=chosen,
                        val_last=float(trace[-1]['validation']),val_best=float(trace[chosen-1]['validation']),
                        last_minus_earlier=p['A_Dice']-a['A_Dice'],validation_minus_earlier=b['A_Dice']-a['A_Dice'],
                        validation_minus_last=b['A_Dice']-p['A_Dice']))
    table=[summarize([x[mode] for x in rows],endpoint=mode) for mode in records]
    for name in ['last_minus_earlier','validation_minus_earlier','validation_minus_last']:
        diffs=[x[name] for x in rows]
        changes.append(summarize(diffs,pair=name,positive=sum(x>0 for x in diffs)))
    site_level=[]
    for index,site in enumerate(sites):
        for mode in records:
            site_level.append(summarize([records[mode][i]['site_means'][index] for i in seeds],site=site,endpoint=mode))
    source=split('methods.csv')
    for label in ['medical_50','short']:
        for method in ['TED','CauAug']:
            group=[r for r in source if r['schedule']==label and r['method']==method]
            assert sorted(int(r['seed']) for r in group)==seeds
            values=[float(r['A_Dice']) for r in group]
            deltas.append(summarize(values,method=method,schedule=label,**{f'minus_{r["endpoint"]}':st.mean(values)-r['mean'] for r in table}))
    save('by_seed.csv',rows)
    save('summary.csv',table)
    save('by_site.csv',site_level)
    save('changes.csv',changes)
    save('comparison.csv',deltas)
    print('Verified 750 validation epochs, 10 formal endpoints and five prior runs.')
    for v in table:print(v['endpoint'],round(v['mean'],4),round(v['sample_sd'],4))
if __name__=='__main__':main()
