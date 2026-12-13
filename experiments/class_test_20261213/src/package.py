"""Export only selected aggregate values. No raw predictions, values per patient, paths or model artifacts."""
from pathlib import Path as P
import json
from mapping import SHORT
def read(p):return json.loads(p.read_text())
def export():
    folder=P('export');folder.mkdir(mode=0o700,exist_ok=True)
    stats=read(P('state/verified.json'))
    records=[]
    fields={'group','method','seed','split','d','wcd','fg','matched_wcd','matched_fg','parameters','errors','prior','values','previous','kind','max_class_gap_pp'}
    for file in sorted(P('summary').glob('*.json')):
        data=read(file)
        assert data['split']=='test' and data['group'] in SHORT
        row={k:v for k,v in data.items() if k in fields}
        keep=('seed','n_epochs','mib','lr','baseline_size','minibatch_size','buffer_size','batch_size','complete','nan','multihead','origin')
        row['config']={k:v for k,v in data.get('config',{}).items() if k in keep}
        if 'values' in row:
            assert list(map(len,row['values']))==[3,5,7]==list(map(len,row['previous']))
        if 'd' in row:
            assert len(row['d'])==3
            for j,a in enumerate(row['d']):
                assert a is None or len(a)==j+1
        records.append(row)
    assert len(records)==stats['records']==stats['planned']
    for name,z in [('aggregates',records),('verification',stats)]:
        raw=json.dumps(z,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        assert not any(p in raw for p in ('/data/','/home/','/Users/','"cases":','"stages": [','"case_dice":'))
        (folder/(name+'.json')).write_text(raw+'\n')
    return len(records)
if __name__=='__main__':print(export())
