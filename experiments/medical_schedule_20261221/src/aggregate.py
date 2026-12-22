"""Rebuild public tables from six-by-six, site-aggregated foreground Dice matrices."""
import csv,json,math,statistics as st
from pathlib import Path as P
D=P(__file__).resolve().parents[1]/'results' if '__file__' in globals() else P('results')
METHODS={'ted':'TED','cauaug':'CauAug'}
SITES=['BIDMC','HK','ISBI','UCL','ISBI_1.5','I2CVB']
def dump(path,rows):
    with (D/path).open('w',newline='') as f:
        h=csv.DictWriter(f,fieldnames=list(rows[0]))
        h.writeheader();h.writerows(rows)
def load(path):
    with (D/path).open() as f:return list(csv.DictReader(f))
def describe(rows,keys,metrics):
    groups={}
    for r in rows:groups.setdefault(tuple(r[j] for j in keys),[]).append(r)
    detail=[]
    for fields,block in groups.items():
        for metric in metrics:
            values=[float(row[metric]) for row in block]
            assert all(math.isfinite(x) for x in values)
            detail.append({**dict(zip(keys,fields)),'metric':metric,'n':len(values),'mean':st.mean(values),'sample_sd':st.stdev(values) if len(values)>1 else None})
    return detail
def historical():
    rows=load('validation_history.csv')
    assert len(rows)==28 and len({(v['method'],v['schedule'],v['mode'],v['seed']) for v in rows})==28
    dump('history_summary.csv',describe(rows,['method','schedule','mode'],['acquisition','final','old5','old6','last_change']))
def build():
    rows=[];sites=[];pairs=[]
    for key,method in METHODS.items():
        configs=[]
        for seed in range(1,6):
            r=json.loads((D/f'{key}_{seed}.test.json').read_text())
            assert r['method']==key and r['seed']==seed
            configs.append(r['config'])
            z=r['matrix'];b=r['initial'];ref=r['reference']
            assert len(z)==len(b)==6 and all(len(a)==6 for a in z) and len(ref)==5 and min(ref)>0
            assert all(0<=v<=100 for v in sum(z,[])+b+ref)
            diag=[line[k] for k,line in enumerate(z)]
            final=z[-1];old=[k for k in range(5) if diag[k]>0]
            assert old
            bw=100*st.mean(final[j]/diag[j]-1 for j in old)
            new=[diag[k]/ref[k-1] for k in range(1,6)]
            transfer=[z[i][j]-b[j] for i in range(6) for j in range(i+1,6)]
            assert len(transfer)==15
            score=dict(A_Dice=st.mean(final),acquisition=st.mean(diag),old_initial=st.mean(diag[:5]),old_final=st.mean(final[:5]),old_change_pp=st.mean([final[j]-diag[j] for j in range(5)]),BWTR=bw,RMA=st.mean(new),E_FWT=st.mean(transfer))
            for field in ('acquisition','BWTR','RMA','E_FWT','A_Dice','old_final'):
                expected=r[{'A_Dice':'final','old_final':'old6'}.get(field,field)]
                assert abs(score[field]-expected)<1e-8
            row=dict(method=method,backbone='ResUNet',seed=seed,**score)
            rows.append(row)
            for i,site in enumerate(SITES):
                sites.append(dict(method=method,seed=seed,site=site,initial=b[i],acquisition=diag[i],after_five=z[4][i] if i<5 else None,final=final[i],reference=ref[i-1] if i else None,change=final[i]-diag[i]))
            pairs.append(dict(method=method,seed=seed,acquisition=score['acquisition'],stage5=st.mean(z[4][:5]),stage6=score['old_final'],last_change=st.mean([z[5][j]-z[4][j] for j in range(5)]),A_Dice=score['A_Dice']))
        assert configs[1:]==configs[:1]*4
    dump('by_seed.csv',rows)
    dump('by_site.csv',sites)
    dump('final_transition.csv',pairs)
    dump('transition_summary.csv',describe(pairs,['method'],['acquisition','stage5','stage6','last_change','A_Dice']))
    dump('summary.csv',describe(rows,['method','backbone'],list(score)))
    old=load('earlier_by_seed.csv')
    metrics=list(score)
    for rec in old:
        rec['schedule']='shared' if rec['backbone']=='ResUNet' else 'medical'
    for rec in rows:rec['schedule']='medical'
    dump('comparison.csv',describe(old+rows,['method','backbone','schedule'],metrics))
    delta=[]
    for rec in rows:
        a,=[v for v in old if v['method']==rec['method'] and v['backbone']=='ResUNet' and int(v['seed'])==rec['seed']]
        delta.append(dict(method=rec['method'],seed=rec['seed'],**{k:rec[k]-float(a[k]) for k in ('A_Dice','acquisition','old_final','BWTR','E_FWT')}))
    dump('vs_previous.csv',delta)
    dump('change_summary.csv',describe(delta,['method'],['A_Dice','acquisition','old_final','BWTR','E_FWT']))
    print('Verified ten six-site matrices, 150 future-site pairs and 50 independent ratios.')
if __name__=='__main__':
    historical()
    if (D/'cauaug_5.test.json').exists():build()
