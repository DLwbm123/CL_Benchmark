"""Run on the original storage volume after all stages finish. Export only numeric audit data."""
from resample import read, save, SEEDS, MED, SIZES, P, math, np, itertools
import os, time, csv
base=P.cwd()
phase=os.environ['SECTION']
if phase=='clinical':
    z=read('summary/medical_matrices.json')
    assert z['stage_task_cells']==210 and z['seed_order_runs']==10 and z['max_error']<1e-8
    s=read('state/medical_val.json')
    assert s['count']==10 and s['max_difference']<=.001
    matches=0
    for m in ['cauaug','ted']:
        for seed in MED:
            val,test=[read('private/'+m+'_'+str(seed)+'_'+k+'.json') for k in ['val','test']]
            assert val['epochs']==test['epochs'] and all(1<=a<=50 for a in val['epochs'])
            assert val['max_difference']<=.001
            matches+=len(val['epochs'])
            for t in range(6):
                assert [len(d) for d in test['stages'][t]]==SIZES[:t+1]
    assert matches==60
    finite=read('summary/finite.json')['rows']
    assert all(int(r['flags']['seed'])==r['seed'] for r in finite if r['flags']['seed'] is not None)
    levels=[s for r in finite for s in r['records']]
    nbad=sum(1 for z in levels if z['available'] and not z['finite'])
    absent=sum(1 for z in levels if not z['available'])
    assert not any(r['method']!='lwf' and any(not z.get('finite',False) for z in r['records']) for r in finite)
    a=read('summary/anomaly.json');errors={}
    history=read('summary/log_checks.json')['rows']
    for key,v in a['per_path'].items():
        if key=='dan_matched':continue
        m,t=key.split('_')
        expected=[z['WCD']['latest'] for z in history if z['method']==m and z['variant']==t and z['setting']=='seq-mmwhs']
        assert len(expected)==5
        errors[key]=[x-y for x,y in zip(v['legacy']['values'],expected)]
        if m!='dan':assert max(map(abs,errors[key]))<.1
    replay=read('summary/replay.json')
    assert all(len(v)==5 and [z['seed'] for z in v]==SEEDS for v in replay.values())
    delta=max(abs(t['delta']) for r in replay.values() for t in r)
    assert delta<.1
    # No subject-specific results in this file.
    save('summary/integrity.json',dict(sequences=len(finite),expected_slots=len(levels),missing=absent,
         invalid=nbad,passed=len(levels)-nbad-absent,paired_validation_snapshots=matches,
         validation_cells=210,max_val_gap=s['max_difference'],max_organ_gap_pp=delta,class_gaps_pp=errors))
    print('PASS clinical + archive',len(levels),nbad,absent,delta)
elif phase=='final':
    assert read('state/qualified.json')['checks_passed']
    for file,count,nruns in [('medical',210,10),('ordering',1620,45),('repaired',50,5)]:
        stats=read(f'summary/{file}_matrices.json')
        assert stats['max_error']<1e-8 and stats['stage_task_cells']==count and stats['seed_order_runs']==nruns
    labels=['BIDMC','HK','ISBI','UCL','ISBI_1.5','I2CVB']
    permutations=[[1,2,3,4,5,6],[6,5,4,3,2,1],[3,5,6,4,1,2]]
    train_sizes=[301,168,345,166,582,704]
    decision=read('state/source.json')
    assert (decision['source']=='fresh')==(decision['available']>decision['threshold'])
    rows=[];archives=0
    for j,m,s in itertools.product(range(3),['sgd','ewc','er'],SEEDS):
        key=f'o{j}_{m}_{s}'
        ev=read('private/'+key+'.json')
        assert ev['order']==permutations[j] and ev['method']==m and ev['seed']==s and len(ev['stages'])==6
        assert all([len(x) for x in r]==SIZES for r in ev['stages'])
        if j==0 and decision['source']=='archived':
            assert ev['source']=='archive' and ev['archive_match']
            archives+=1
            continue
        train=read('state/'+key+'.json')
        assert train['order']==permutations[j] and len(train['stages'])==6
        assert sum(q['updates'] for q in train['stages'])==42750
        bn=0
        for t,site in enumerate(permutations[j]):
            n=train_sizes[site-1]
            d=train['stages'][t]
            assert d['position']==t+1 and d['site']==labels[site-1] and d['slices']==n
            assert d['epoch']==150 and d['updates']==150*math.ceil(n/8)
            assert d['seed']==s and d['method']==m and len(d['loss'])==150 and np.isfinite(d['loss']).all()
            bn+=d['updates']+(n if m=='ewc' else 0)
            assert d['bn']==bn and d['shared_first']==(t==0 and m=='ewc')
            if d['shared_first']:assert d['loss']==read(f'state/o{j}_sgd_{s}_t1.json')['loss']
            assert P('weights/'+key+f'_t{t+1}.pt').is_file()
            rows.append(dict(order=j,method=m,seed=s,position=t+1,site=site,slices=n,
                       updates=d['updates'],shared_first=d['shared_first'],bn=bn,first_loss=d['loss'][0],
                       last_loss=d['loss'][-1],duration=d['duration'],peak_allocator_mib=d['peak']))
    assert len(rows)+6*archives==270
    repair=read('summary/repaired.json')['trace']
    assert sum(o['stages'] for o in repair.values())==25
    z=read('summary/splits.json')
    assert len(z['rows'])==40 and len(set((r['method'],r['seed']) for r in z['rows']))==40
    assert len(read('summary/class_batch1.json')['rows'])==5
    ref=read('summary/class_reference.json')
    assert ref['test']['gap']>.1 and ref['val']['gap']<=.1
    assert all(len(set(x['check']['match'])-{'val','test','both','unresolved'})==0 for x in z['checks'].values() if 'check' in x)
    assert sum(len(x['check']['match']) for x in z['checks'].values() if 'check' in x)==35
    for d in z['rows']:
        i=d['seed']-1;m=d['method']
        for src,mat in d['matrices'].items():
            assert [len(v) for v in mat]==[1,2,3]
            for key,v in [('A',np.mean(mat[-1])),('BWT',np.mean([mat[2][k]-mat[k][k] for k in [0,1]]))]:
                assert abs(v-z['checks'][m][src][key]['values'][i])<1e-9
    controls=[read(p) for p in sorted(P('state').glob('control_*.json'))]
    assert len(set(c['device'] for c in controls))==1 and len(set(c['start'] for c in controls))==1
    assert all(c['status'] in ('complete','failed') for c in controls)
    rejected=[c.get('job') for c in controls if c['status']=='failed']
    assert set(rejected)<=set(['classread1','classread2']),rejected
    start=controls[0]['start'];end=max(c['time'] for c in controls)
    assert end-start<24*3600
    used=sum(p.stat().st_blocks*512 for p in base.rglob('*') if p.exists() and not p.is_symlink())
    assert used<38_000_000_000
    # Each fresh arm must have exactly one completion event, even when multiple queues shared the card.
    by_worker={}
    for log in P('logs').glob('*.log'):
        with log.open(errors='ignore') as stream:
            for line in stream:
                if '"complete": "o' not in line or '"duration":' not in line: continue
                import json
                payload=json.loads(line)
                item=payload['complete']
                assert item not in by_worker,item
                by_worker[item]='tail' if log.name.startswith('tail') else 'main'
    assert len(by_worker)==45-archives
    tail_runs=[k for k,v in by_worker.items() if v=='tail']
    if tail_runs:assert len(tail_runs)==6 and all(k.endswith('_5') for k in tail_runs)
    save('summary/execution.json',dict(seconds=end-start,devices=1,tail_runs=tail_runs,completed_queues=sum(c['status']=='complete' for c in controls),
         failed_queues=sum(c['status']=='failed' for c in controls),allocated_at_audit_bytes=used,
         order_trajectories=45,archive_order_sequences=archives,order_stages_fitted=sum(not x['shared_first'] for x in rows),
         order_stages_shared=sum(x['shared_first'] for x in rows),
         order_optimizer_steps_executed=sum(x['updates'] for x in rows if not x['shared_first']),
         order_stages=rows,repair=repair,qualification=read('state/qualified.json')))
    print('PASS final',len(rows),archives,used,end-start)
else:raise KeyError(phase)
