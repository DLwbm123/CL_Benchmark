"""Check final-model coverage and original score agreement using public aggregate records."""
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
prev = root.parent / 'qualitative_20261227' / 'results'
def read(folder, key):
    return json.loads((folder / (key + '.json')).read_text())

def identify(r):
    return r['group'], r['method'], r['stage'], r['dataset'], r['seed']

def audit():
    rows = read(root/'results', 'aggregate')
    totals = read(root/'results', 'verification')
    common = ['sgd', 'ewc_on', 'er', 'dan', 'joint']
    special = {'D':['ted', 'cauaug'], 'C':['mib', 'ewf'], 'O':['clnet']}
    expected = {(j,k,t,d,i) for j,t,i,n in [('D',6,4,6),('C',3,2,1),('O',4,3,4)]
                for k in common + special[j] for d in range(n)}
    assert len(rows) == len(expected) == 73 and {identify(r) for r in rows} == expected
    new = [r for r in rows if not r['reused']]
    assert len(new) == 35 and all(r['group']=='D' and r['dataset']!=3 for r in new)
    assert all(r['passed'] and abs(r['score']-r['archive']) <= r['max_error_pp']+1e-10 and
               r['max_error_pp'] < 1e-7 for r in rows)
    for tag in ('D','C','O','new','all'):
        part = new if tag=='new' else rows if tag=='all' else [r for r in rows if r['group']==tag]
        assert totals[tag] == dict(comparisons=len(part),
                                  slice_predictions=sum(r['slices'] for r in part),
                                  max_error_pp=max(r['max_error_pp'] for r in part))
    if (prev/'aggregate.json').is_file():
        old = {identify(r):r for r in read(prev,'aggregate')}
        assert all(old[identify(r)]['score']==r['score'] for r in rows if r['reused'])
        print('Checked 38 retained records against earlier run.')
    print('Final series, scores and totals verified.',totals['all'])
    for method in common + special['D']:
        a = [r['score'] for r in rows if r['group']=='D' and r['method']==method]
        print(method,'mean foreground Dice, six sites, illustrated seed only',round(mean(a),2))

if __name__=='__main__':
    audit()
