"""Tidy per-seed and paired summaries on the reported percentage scales."""
import csv, json
from pathlib import Path
from aggregate import names,titles,load,pair
import statistics as st

def write(name,rows):
    with Path(name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def build():
    previous=Path('../task_identity_20261212')
    if not previous.exists():previous=Path('../run_20261212_routing')
    long=[];wide=[]
    for idx,title in enumerate(titles):
        group={}
        for seed in range(1,6):
            archive=load(previous,idx,seed)
            final=load('final',idx,seed)
            reference=final['summary']['oracle']['a_dice']
            for encoder in ['oracle','moving','fixed','compact','input']:
                for metric in (['known'] if encoder=='oracle' else ['cosine','mahalanobis']):
                    source=archive if encoder=='moving' else final
                    field='oracle' if encoder=='oracle' else (metric if encoder=='moving' else encoder+'_'+metric)
                    result=source['summary'][field]
                    vals=dict(a_dice_pct=result['a_dice'],known_id_gap_pp=reference-result['a_dice'],
                              bwt_pp=result['bwt'],bwtr_pct=result['bwtr'],
                              task_accuracy_pct=result['accuracy'] if encoder!='oracle' else None,
                              macro_recall_pct=result['macro'] if encoder!='oracle' else None,
                              earlier_task_recall_change_pp=result['routing_change'] if encoder!='oracle' else None,
                              ood_auroc_pct=result.get('auroc'),ood_fpr95_pct=result.get('fpr95'))
                    row=dict(model=title,encoder=encoder,metric=metric,seed=seed)
                    row.update({k:100*v if v is not None else None for k,v in vals.items()})
                    long.append(row)
                    group.setdefault((encoder,metric),[]).append(row)
        for (encoder,metric),seeds in group.items():
            row=dict(model=title,encoder=encoder,metric=metric,n=len(seeds))
            for name in list(seeds[0])[4:]:
                row[name+'_mean'],row[name+'_sd']=pair(x[name] for x in seeds)
            wide.append(row)
    assert len(wide)==54 and len(long)==270
    write('per_seed.csv',long)
    write('summary.csv',wide)
if __name__=='__main__':build()
