"""Recreate the validation decision and all aggregate tables using only the standard library."""
import ast,csv,json,math,runpy
from pathlib import Path
from statistics import mean, stdev
HERE=Path(__file__).resolve().parent
ROOT=HERE/'results'
RULE=runpy.run_path(str(HERE/'src/decision.py'))
KEYS,DEV,FORMAL=[RULE[name] for name in ('KEYS','DEV','FORMAL')]
REF=ast.literal_eval(next(x[4:] for x in (HERE/'src/worker.py').read_text().splitlines() if x.startswith('REF=')))
SITES=['BIDMC','HK','ISBI','UCL','ISBI_1.5','I2CVB']
FIELDS=('final','acquisition','old5','old6','last_change','BWTR','RMA','E_FWT')
def rd(path):
    return json.loads(path.read_text())
def close(x,y):
    assert math.isclose(x,y,abs_tol=1.e-6,rel_tol=1.e-8),(x,y)
def write(filename,fields,rows):
    with (ROOT/filename).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields)
        w.writerows(rows)
def checked(row):
    x=row['matrix'];initial=row['initial']
    assert len(x)==len(initial)==6 and all(len(y)==6 for y in x)
    assert all(0<=v<=100 for y in x+[initial] for v in y)
    diag=[x[i][i] for i in range(6)]
    earlier=[i for i in range(5) if diag[i]>0]
    assert earlier and len(earlier)==row['eligible']
    scores=dict(acquisition=mean(diag),final=mean(x[-1]),old5=mean(x[4][:5]),old6=mean(x[5][:5]),
                BWTR=100*mean((x[-1][i]-diag[i])/diag[i] for i in earlier))
    for k,v in scores.items():close(v,row[k])
    scores['last_change']=scores['old6']-scores['old5']
    return scores
def formal(row,seed):
    scores=checked(row)
    x=row['matrix'];r=REF[seed-1]
    scores['E_FWT']=mean(x[i][j]-row['initial'][j] for i in range(5) for j in range(i+1,6))
    scores['RMA']=mean(x[i][i]/r[i-1] for i in range(1,6))
    for name in ('E_FWT','RMA'):close(scores[name],row[name])
    return scores
def decision(dev,lock):
    assert lock['finalized'] and lock['dev']==list(DEV)
    rows=[]
    for m in KEYS:
        control=dev[m]['1'];new=dev[m]['8']
        for pair in (control,new):assert [r['seed'] for r in pair]==list(DEV)
        verdict=RULE['gate'](new,control)
        for k,v in verdict.items():
            ref=lock['validation'][m][k]
            if isinstance(v,list):
                assert len(ref)==len(v)
                for a,b in zip(v,ref):close(a,b)
            elif isinstance(v,bool):assert v is ref
            else:close(v,ref)
        assert RULE['recipe'](m,verdict['accepted'])==lock['choices'][m]
        for c,n in zip(control,new):
            rows.append([m,c['seed'],c['final'],n['final'],n['final']-c['final'],c['acquisition'],n['acquisition'],n['acquisition']-c['acquisition'],lock['choices'][m]['fg']])
    write('development.csv',['method','seed','CE','weighted_CE','delta','acq_CE','acq_weighted_CE','acq_delta','selected_fg_weight'],rows)
def main():
    lock=rd(HERE/'state/locked.json')
    decision(rd(ROOT/'development.json'),lock)
    archive=rd(ROOT/'test.json')
    results=rd(ROOT/'summary.json')
    diag=rd(ROOT/'diagnostics.json')
    assert results['choices']==lock['choices']
    all_scores={};summary=[];seeds=[];sites=[];extra=[];sensitivity=[]
    for m in KEYS:
        selected=lock['choices'][m]['fg']
        assert sorted(archive[m])==(['1','8'] if selected==8 else ['1'])
        for split in ('val','test'):
            for weight in (['1','8'] if split=='val' else archive[m]):
                a=diag[split][m][weight]
                for window,v in a.items():
                    close(v['recall']+v['fp_over_gt'],100*v['volume_ratio'])
                    extra.append([m,split,weight,window,v['dice'],v['recall'],v['fp_over_gt'],v['volume_ratio']])
                if split=='val':
                    vals=rd(ROOT/'development.json')[m][weight]
                    for k in ('acquisition','final'):close(mean(r[k] for r in vals),a[k]['dice'])
        dataset=archive[m];columns={}
        for name,records in dataset.items():
            weight=int(name)
            assert [r['seed'] for r in records]==list(FORMAL)
            data=[]
            for r in records:
                assert r['updates']==42750 and r['split']=='test'
                assert r['config']==RULE['recipe'](m,weight==8)
                s=r['seed'];row=r['values']['slice'];sc=formal(row,s);data.append(sc)
                for u,v in zip(row['initial'],dataset['1'][s-1]['values']['slice']['initial']):close(u,v)
                seeds.append([m,s,weight,weight==selected,*[sc[k] for k in FIELDS],sc['final']-dataset['1'][s-1]['values']['slice']['final']])
                x=row['matrix']
                for j,site in enumerate(SITES):
                    sites.append([m,s,weight,site,x[j][j],x[4][j] if j<5 else '',x[5][j],x[5][j]-x[j][j]])
            columns[weight]={k:[sc[k] for sc in data] for k in FIELDS}
            for k in ('acquisition','final','old5','old6'):close(mean(columns[weight][k]),diag['test'][m][name][k]['dice'])
            for k,values in columns[weight].items():summary.append([m,weight,weight==selected,k,len(values),mean(values),stdev(values)])
        frozen=columns[selected];all_scores[m]=frozen['final']
        gains=[u-v for u,v in zip(frozen['final'],columns[1]['final'])]
        for k,ref in results['methods'][m].items():
            data=gains if k=='difference' else frozen[k]
            assert len(ref['seeds'])==len(data)==5
            for a,b in zip(data,ref['seeds']):close(a,b)
            close(mean(data),ref['mean']);close(stdev(data),ref['sd'])
        if selected==8:sensitivity.append((m+'_8_minus_1',gains,diag['test'][m]['paired']))
        print(m,selected,'final %.3f +/- %.3f, paired change %+.3f'%(mean(frozen['final']),stdev(frozen['final']),mean(gains)))
    sensitivity.append(('selected_cauaug_minus_ted',[b-a for b,a in zip(all_scores['cauaug'],all_scores['ted'])],diag['test']['between_selected']))
    diffs=[]
    for title,vals,item in sensitivity:
        assert len(vals)==len(item['delta'])==5
        for a,b in zip(vals,item['delta']):close(a,b)
        close(mean(vals),item['mean']);close(stdev(vals),item['sd'])
        diffs.append([title,mean(vals),stdev(vals),sum(v>0 for v in vals),*item['interval']])
    write('summary.csv',['method','fg_weight','selected','metric','n','mean','sample_sd'],summary)
    write('seeds.csv',['method','seed','fg_weight','selected',*FIELDS,'delta_vs_control'],seeds)
    write('sites.csv',['method','seed','fg_weight','site','at_acquisition','after_5_for_old_sites','final','change_since_acquisition'],sites)
    write('errors.csv',['method','split','fg_weight','window','dice_percent','recall_percent','fp_per_gt_percent','pred_over_gt_ratio'],extra)
    write('paired.csv',['contrast','mean','sample_sd','positive_seeds','percentile_2.5','percentile_97.5'],diffs)
if __name__=='__main__':main()
