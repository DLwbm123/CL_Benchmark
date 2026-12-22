"""Create aggregate-only validation tables from locally held development records."""
import csv,json,statistics as st
from pathlib import Path as P
D=P('results')
labels={'ted':'TED','cauaug':'CauAug'}
get=lambda p:json.loads(P(p).read_text())
def write(name,rows):
    with (D/name).open('w',newline='') as f:
        h=csv.DictWriter(f,list(rows[0]))
        h.writeheader();h.writerows(rows)
def main():
    flag=P('state/locked.json')
    lock=get(flag) if flag.exists() else None
    source=next(v for v in (P('../20261221_03'),P('../run_20261221_03')) if (v/'state/locked.json').exists())
    prev=get(source/'state/locked.json')
    ref=get(source/'results/unet_validation.json')
    entries={}
    for fname in sorted(P('spec').glob('*.json')):
        spec=get(fname)
        for x in spec['runs']:
            k=x['key'];seed=x['seed'];cfg=x['config'];cid=cfg['id']
            assert (k,seed,cid) not in entries
            entries[k,seed,cid]=(cfg,fname.stem)
    rows=[];allrows=[]
    for k,method in labels.items():
        target=st.mean(x['final'] for x in ref if x['method']==k)-5
        prior=prev['decisions'][k]['seed17'][prev['selected'][k]['id']]
        floor=max(70.,prior['slice']['acquisition']-5.)
        values={(17,'O'):prior}
        for (key,seed,cid),(cfg,tag) in entries.items():
            if key!=k:continue
            f=D/f'{k}_{seed}_{cid}.json'
            if not f.exists():
                assert lock is None
                continue
            r=get(f)
            assert r['development'] and r['method']==k and r['seed']==seed and r['config']==cfg
            values[seed,cid]=r
        for (seed,cid),r in sorted(values.items()):
            z=r['slice'];cfg=r['config'];mat=z['matrix']
            assert abs(st.mean(mat[-1])-z['final'])<1.e-8
            assert abs(st.mean([line[j] for j,line in enumerate(mat)])-z['acquisition'])<1.e-8
            baseline=values.get((seed,'O'))
            changes=z['final']-baseline['slice']['final'] if baseline else None
            detail=lock['decisions'][k]['candidates'].get(cid,{}) if lock else {}
            if detail:
                assert abs(detail[f'final_{seed}']-z['final'])<1.e-8
            rows.append(dict(method=method,seed=seed,candidate=cid,epochs=cfg.get('epochs',50),batch=cfg.get('batch',4),
                      lr=cfg['lr'],encoder_ratio=cfg.get('encoder_rate',1),distillation=cfg['lam'],geometry=cfg.get('spatial',0),
                      foreground_ce=cfg.get('foreground',1),acquisition=z['acquisition'],final=z['final'],BWTR=z['BWTR'],
                      mean_old_five_after_site_5=z['old5'],mean_old_five_after_site_6=z['old6'],last_change=z['old6']-z['old5'],
                      change_from_O=changes,floor=floor,acquisition_pass=z['acquisition']>=floor,target=target,
                      reaches_target=z['final']>=target,mean_paired_gain=detail.get('mean_delta'),
                      selected=lock['decisions'][k]['winner']==cid if lock else None))
            for i,line in enumerate(mat,1):
                allrows.append(dict(method=method,seed=seed,candidate=cid,stage=i,**{'site_'+str(j):v for j,v in enumerate(line,1)}))
    write('development.csv',rows)
    # The supplementary local matrices can include single-patient sites. Keep them private.
    P('private').mkdir(exist_ok=True)
    write('../private/development_matrices.csv',allrows)
    if lock:
        (D/'choices.json').write_text(json.dumps(lock,indent=2,allow_nan=False)+'\n')
    print(len(rows),'development rows,',len(allrows),'private stage rows')
if __name__=='__main__':main()
