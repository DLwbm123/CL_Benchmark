"""Use the published aggregate baseline when earlier training weights are not available."""
import csv,json,time
from pathlib import Path as P
def main():
    dst=P('results/history.json')
    mark=P('state/history.done')
    assert not dst.exists() and not mark.exists()
    with P('results/validation_history.csv').open() as fp:rows=list(csv.DictReader(fp))
    entries=[]
    for row in rows:
        entries.append(dict(method=row['method'].lower(),seed=int(row['seed']),schedule=row['schedule'],norm=row['mode'],
                            **{name:float(row[name]) for name in ('acquisition','final','old5','old6')}))
    assert {(r['method'],r['schedule'],r['seed'],r['norm']) for r in entries}=={
        (key,schedule,s,norm) for key in ('ted','cauaug') for norm in ('slice','frozen') for schedule in ('adam','sgd')
        for s in ([41,43] if schedule=='adam' else [1,2,3,4,5])}
    assert len(entries)==28
    dst.write_text(json.dumps(entries,allow_nan=False))
    mark.write_text(json.dumps(dict(time=time.time(),source='published_aggregates',local_history_recomputed=False)))
if __name__=='__main__':main()
