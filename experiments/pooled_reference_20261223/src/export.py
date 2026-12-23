"""Export aggregate-only learning curves from an audited private run to a local CSV."""
import csv,json
from pathlib import Path as P
from audit import validate
def export():
    result=validate()
    assert result['test_patient_scores']==310
    fields=['seed','epoch','updates','lr','loss','validation']
    items=[]
    for seed in range(1,6):
        rows=json.loads(P(f'private/trace_{seed}.json').read_text())['trace']
        for row in rows:
            assert set(row)==set(fields[1:])
            items.append(dict(seed=seed,**row))
    assert len(items)==750
    with P('results/learning.csv').open('w',newline='') as handle:
        output=csv.DictWriter(handle,fields)
        output.writeheader()
        output.writerows(items)
    return result
if __name__=='__main__':print(json.dumps(export()))
