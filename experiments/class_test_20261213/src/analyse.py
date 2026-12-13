"""Derive the test metrics and five-seed ranks using the supplied aggregate matrices."""
import csv, json, math, statistics as st, sys, itertools
from pathlib import Path as P
from collections import defaultdict, Counter
from mapping import PAPER,SHORT,NATIVE,EXTRAS,METRICS,track
ROOT=P(__file__).resolve().parent.parent
def read(path):return P(path).read_text(encoding='utf8')
def as_json(path):return json.loads(read(path))
def encode(path,data):
    P(path).write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
def csvout(path,columns,rows,bom=False):
    path=P(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8-sig' if bom else 'utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n');writer.writerow(columns)
        for r in rows:
            assert len(r)==len(columns)
            writer.writerow([round(v,9) if isinstance(v,float) else v for v in r])
def group_rows(rows):
    groups=defaultdict(dict)
    for row in rows:
        k=row['group'];i=row['seed']
        assert k in SHORT and row['split']=='test'
        assert (i in range(1,6)) or (i is None and k.endswith('_unnumbered'))
        assert i not in groups[k]
        groups[k][i]=row
    return groups
def per_seed(row,reference):
    cell=row['d']
    assert len(cell)==3
    for t,r in enumerate(cell):
        if r is not None:
            assert len(r)==t+1 and all(0<=v<=100 and math.isfinite(v) for v in r)
    d={}
    if cell[-1] is not None:d['A-Dice']=st.mean(cell[-1])
    if all(cell):
        if all(cell[k][k]>0 for k in [0,1]):
            d['BWTR']=100*st.mean((cell[-1][k]-cell[k][k])/cell[k][k] for k in [0,1])
        if reference and all(reference['d']) and all(reference['d'][k][k]>0 for k in [1,2]) and row['group']!='rma':
            d['RMA']=st.mean(cell[k][k]/reference['d'][k][k] for k in [1,2])
    if 'wcd' in row:
        assert 0<=row['wcd']<=100 and 0<=row['fg']<=100
        d.update(WCD=row['wcd'],foreground=row['fg'])
    if 'matched_wcd' in row:
        d.update(controller_WCD=row['matched_wcd'],controller_fg=row['matched_fg'])
    p=row.get('parameters',[])
    if len(p)==3 and all(p):d['MPE']=(p[2]-p[0])/(2*p[0])
    return d
def native_seed(r,groups):
    values=r['values']
    assert list(map(len,values))==[3,5,7]
    start=values[0]
    if r['kind']=='patient':
        method=r['group'].split('_')[1]
        start=[st.mean(v) for v in zip(*(groups['native_'+method+'_'+k][r['seed']]['values'][0] for k in ('disjoint','reuse')))]
    final=values[-1];learned=start+values[1][3:5]
    return dict(foreground=st.mean(final)*100,old=st.mean(final[:5])*100,new=st.mean(final[5:])*100,
                old_BWT=100*st.mean(a-b for a,b in zip(final[:5],learned)))
def collect(rows):
    groups=group_rows(rows)
    vals={}
    for g in sorted(groups):
        vals[g]={}
        for i,row in sorted(groups[g].items()):
            if g.startswith('native_'):d=native_seed(row,groups)
            else:d=per_seed(row,groups['rma'].get(i))
            vals[g][i]=d
    return groups,vals
def stats(vals):
    res={}
    for g,rows in vals.items():
        res[g]={}
        for k in sorted(set(key for d in rows.values() for key in d)):
            v={i:d[k] for i,d in rows.items() if k in d}
            data=list(v.values())
            res[g][k]=dict(n=len(v),mean=st.mean(data),sd=st.stdev(data) if len(data)>1 else None,
                           complete=set(v)=={1,2,3,4,5},values=data)
    return res
def rank(x,ndigits=10):
    rounded={k:round(v,ndigits) for k,v in x.items()}
    return {k:1+sum(a>v for a in rounded.values())+(sum(a==v for a in rounded.values())-1)/2 for k,v in rounded.items()}
def concordance(x,y):
    assert set(x)==set(y)
    rx=rank(x);ry=rank(y);counts=Counter()
    changes=[]
    for l,r in itertools.combinations(x,2):
        a=rx[l]-rx[r];b=ry[l]-ry[r]
        k=('tied_both' if a==b==0 else 'paper_tie' if a==0 else 'test_tie' if b==0 else 'same' if a*b>0 else 'reversed')
        counts[k]+=1
        if k!='same':changes.append((l,r,k))
    s,d=counts['same'],counts['reversed']
    den=math.sqrt((s+d+counts['paper_tie'])*(s+d+counts['test_tie']))
    return dict(n=len(x),rho=st.correlation(list(rx.values()),[ry[g] for g in rx]) if den else None,
                tau_b=(s-d)/den if den else None,changes=changes,count=dict(counts),
                unchanged=sum(rx[k]==ry[k] for k in x))
def status(row):
    errors=row.get('errors',{})
    if errors:return '|'.join('T'+str(k)+' '+v for k,v in sorted(errors.items()))
    if row['seed'] is None:return 'no seed ID'
    if row['group']=='lwf_repaired':return 'repaired'
    if row['group']=='joint':return 'partial labels only'
    return 'ok'
def make_tables(rows,root,partial=False):
    groups,vals=collect(rows)
    summ=stats(vals)
    dest=root/'tables';dest.mkdir(parents=True,exist_ok=True)
    if not partial:
        assert set(summ)==set(SHORT)
        for g in groups:
            if not g.endswith('unnumbered'):assert set(groups[g])==set(range(1,6))
    # Process every arm without ranking incomplete results, alternative versions, or the reference.
    metrics=[*METRICS,'foreground','controller_WCD','controller_fg','MPE','old','new','old_BWT']
    all_rows=[];counts=[];agg=[];matrices=[];observations=[]
    for g in SHORT:
        if g not in groups:continue
        source=groups[g];seedvals=vals[g]
        for seed,r in sorted(source.items()):
            record=[track(g),g,SHORT[g],seed,status(r)]
            all_rows.append([*record]+[seedvals[seed].get(k) for k in metrics])
            if 'd' in r:
                matrices.append([*record]+[r['d'][t][i] if r['d'][t] else None for t in range(3) for i in range(t+1)])
            prior=r.get('prior')
            if prior and all(r.get('d',[])) and 'wcd' in r:
                gap=max(abs(a-b) for x,y in zip(prior['d'],r['d']) for a,b in zip(x,y))
                observations.append([*record,gap,r['wcd']-prior['wcd'] if prior.get('wcd') is not None else None,None])
            if 'values' in r:observations.append([*record,None,None,r['max_class_gap_pp']])
        failed=[str(seed) for seed,r in source.items() if r.get('errors')]
        counts.append([track(g),g,SHORT[g],len(source),sum(i is not None and not r.get('errors') for i,r in source.items()),
                       ','.join(failed),','.join(str(i) for i,r in source.items() if r.get('config',{}).get('seed') and str(i)!=r['config']['seed'] and i is not None)])
        for k in metrics:
            if k not in summ[g]:continue
            q=summ[g][k]
            agg.append([track(g),g,SHORT[g],k,q['n'],q['mean'],q['sd'],int(q['complete'])])
    recordcols=['track','arm','method','seed','status']
    csvout(dest/'test_seeds.csv',[*recordcols,*metrics],all_rows)
    csvout(dest/'test_summary.csv',['track','arm','method','metric','n','mean','sample_sd','five_seeds'],agg)
    csvout(dest/'coverage.csv',['track','arm','method','records','complete_numbered','failed','header_disagreement'],counts)
    csvout(dest/'stages.csv',[*recordcols,'d11','d21','d22','d31','d32','d33'],matrices)
    csvout(dest/'supplement_audit.csv',[*recordcols,'max_local_gap_pp','WCD_shift_pp','max_native_class_gap_pp'],observations)
    ranks=[]
    for mode,eligible in [('original',list(PAPER)),('including_repair',[k if k!='lwf' else 'lwf_repaired' for k in PAPER])]:
        for k in METRICS:
            pool=[g for g in eligible if g in summ and summ[g].get(k,{}).get('complete')]
            if not pool:continue
            mu={g:summ[g][k]['mean'] for g in pool}
            r=rank(mu)
            per=[rank({g:vals[g][i][k] for g in pool}) for i in range(1,6)]
            loo=[rank({g:st.mean(vals[g][i][k] for i in range(1,6) if i!=s) for g in pool}) for s in range(1,6)]
            for g in sorted(pool,key=r.get):
                ranks.append([mode,k,len(pool),g,SHORT[g],r[g],mu[g],summ[g][k]['sd'],*[r0[g] for r0 in per],
                              min(z[g] for z in loo),max(z[g] for z in loo)])
    csvout(dest/'test_ranks.csv',['set','metric','size','arm','method','mean_rank','test_mean','test_sd','rank_seed_1','rank_seed_2','rank_seed_3','rank_seed_4','rank_seed_5','best_leave_one_seed','worst_leave_one_seed'],ranks)
    return groups,vals,summ
def rebuild(root=ROOT):
    return make_tables(as_json(root/'aggregates.json'),root)
if __name__=='__main__':rebuild()
