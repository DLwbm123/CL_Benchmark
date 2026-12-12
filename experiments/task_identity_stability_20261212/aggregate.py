"""Rebuild summaries from non-identifying, per-seed, per-task aggregates."""
import json,statistics as st
from pathlib import Path
from itertools import product
names=['sgd','ewc_on','er','dan','cit_organ','O2']
titles=['SGD','Online EWC','ER','DAN','CIT Organ','SAM + LoRA']
def load(folder,idx,seed):
    return json.loads((Path(folder)/f'r{idx}_{seed}.json').read_text())
def pair(values):
    x=list(values)
    return [st.mean(x),st.stdev(x)] if None not in x else [None,None]
def pool(rows):
    return {k:pair(r[k] for r in rows) for k in rows[0]}
def save(name,obj):
    Path(name).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def read_all(folder,mode):
    root=Path(folder)
    result={}
    counts=[10,4,7,30] if mode=='final' else [5,2,4,20]
    for idx,m in enumerate(names):
        runs=[load(root,idx,i) for i in range(1,6)]
        keys=list(runs[0]['summary'])
        for i,r in enumerate(runs,1):
            assert (r['seed'],r['method'],len(r['stages']))==(i,m,4)
            for t,z in enumerate(r['stages']):
                assert z['stage']==t+1
                for key in keys:
                    row=z[key]
                    assert [sum(cm) for cm in row['confusion']]==counts[:t+1]
                    assert 0<=row['a_dice']<=z['oracle']['a_dice']+1e-12
                    assert abs(row['macro']-st.mean(row['recall']))<1e-10
                    assert (mode=='final' and t<3 and key!='oracle')==('ood' in row)
                    if 'ood' in row:
                        assert row['ood']['n_id']==sum(counts[:t+1]) and row['ood']['n_ood']==sum(counts[t+1:])
                        assert all(0<=row['ood'][k]<=1 for k in ['auroc','fpr95'])
            if mode=='final':
                assert r['direct']['max_score_error']<=.001 and r['direct']['max_reference_error']<=.001
                assert r['direct']['scored_cases']==96
        final={}
        for key in keys:
            values=pool([x['summary'][key] for x in runs])
            stages=[]
            for t in range(4):
                points=[x['stages'][t][key] for x in runs]
                items=[{k:r[k] for k in ('accuracy','macro','a_dice')} for r in points]
                for j,z in enumerate(items):
                    z['gap']=runs[j]['stages'][t]['oracle']['a_dice']-z['a_dice']
                    if 'ood' in points[j]:
                        z.update({k:points[j]['ood'][k] for k in ['auroc','fpr95']})
                stage=pool(items)
                stage['per_task_recall']=[pair(z['recall'][k] for z in points) for k in range(t+1)]
                stage['per_task_dice']=[pair(z['dice'][k] for z in points) for k in range(t+1)]
                if mode=='valid' and t:
                    stage['old_drift']=pair(st.mean(x['stages'][t]['cosine_drift'][:t]) for x in runs)
                    if key!='oracle':stage['old_margin']=pair(st.mean(z['margins'][:t]) for z in points)
                stages.append(stage)
            values['stages']=stages
            values['worst_macro']=min(x['macro'][0] for x in stages[1:])
            values['max_gap']=max(x['gap'][0] for x in stages[1:])
            if mode!='final':values['passes']=values['worst_macro']>=.95 and values['max_gap']<=.01+1e-12
            final[key]=values
        if mode in ('compact','final'):
            assert all(r['memory']==runs[0]['memory'] for r in runs)
            final['memory']=runs[0]['memory']
        result[m]=final
    save(root/'aggregate.json',result)
    return result

if __name__=='__main__':
    for folder in ['valid','compact','final']:
        if Path(folder).is_dir():
            summary=read_all(folder,folder)
            for key,item in summary[names[0]].items():
                if key=='memory':continue
                print(folder,key,'min macro',round(100*min(z[key]['worst_macro'] for z in summary.values()),3),
                      'max gap pp',round(100*max(z[key]['max_gap'] for z in summary.values()),3))
