"""Export anonymous tables from the published summaries. No private input is used."""
import csv, io, json
from pathlib import Path
from resample import read, SEEDS, MED
root=Path('tables')
root.mkdir(exist_ok=True)
def exists(k):return Path('summary/'+k+'.json').is_file()
def data(k):return read('summary/'+k+'.json')
def emit(name,fields,rows):
    with (root/(name+'.csv')).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields)
        for row in rows:
            assert len(row)==len(fields),(name,len(row),len(fields))
            w.writerow([format(x,'.10g') if isinstance(x,float) else x for x in row])
    print(name,len(rows))
meta=['track','order','aggregation','metric','comparison','unit']
seeds=[];ranks=[];groups=[];pairs=[];mat=[];checks=[]
def record(cols,item,ix,paired=False):
    assert len(ix)==len(item['values'])==5
    for i,x in zip(ix,item['values']):seeds.append(cols+[i,x])
    r=cols+[item['mean'],item['sd']]
    for name in ('seed_95','patient_95','crossed_95'):r+=item.get(name,[None,None])
    if paired:
        pairs.append(r+[item[k] for k in ('positive','equal','negative')]+item.get('omit_one_range',[None,None]))
    else:groups.append(r)
def block(track,order,kind,metric,q,ix,unit='points'):
    prefix=[track,order,kind,metric]
    for m,v in q['arms'].items():record(prefix+[m,unit],v,ix)
    for m,v in q['pairs'].items():record(prefix+[m,unit],v,ix,True)
    if 'ranking' in q:
        z=q['ranking']
        for i,m in enumerate(z['order']):
            ranks.append(prefix+[m,i+1,z['seed_winner_share'][m],z['cross_winner_share'][m],
                                 z.get('omit_one_winner_share',{}).get(m),z['seed_exact_order'],
                                 z['cross_exact_order'],z.get('omit_one_exact_order')])
def export():
    for kind,channel in data('medical')['channels'].items():
        for metric,q in channel.items():block('medical','123456',kind,metric,q,MED)
    if exists('ordering'):
        for kind,channel in data('ordering')['channels'].items():
            for group,v in channel['by_order'].items():
                for metric,q in v.items():block('ordering',group,kind,metric,q,SEEDS)
            for group,v in channel['overall'].items():
                for metric,q in v.items():
                    block('ordering',group,kind,metric,q,SEEDS)
                    block('ordering',group,kind,metric+'_within_seed_range',q['paired_range_over_orders'],SEEDS)
                    for m,d in q['differences_by_order'].items():
                        for name,y in d.items():record(['ordering',group,kind,metric,m+' '+name,'points'],y,SEEDS,True)
    d=data('anomaly')
    for m,z in d['per_path'].items():
        for k,v in z.items():record(['class_diagnostic','fixed','whole_heart',k,m,'points'],v,SEEDS)
    for m in ['dan_matched_minus_original','er_ml_minus_regular']:
        for k,v in d[m].items():record(['class_diagnostic','fixed','whole_heart',k,m,'points'],v,SEEDS,True)
    if exists('repaired'):
        r=data('repaired')
        for k,v in r['heart'].items():record(['class_repair','fixed','whole_heart',k,'lwf','points'],v,SEEDS)
        for kind,a in r['organ'].items():
            for k,v in a.items():record(['organ_repair','fixed',kind,k,'lwf','points'],v,SEEDS)
    if exists('splits'):
        z=data('splits')
        summary=[]
        for m,q in z['checks'].items():
            for part in ('archived','val','test'):
                if part not in q: continue
                for k,v in q[part].items():
                    record(['class_split',part,'local_with_background',k,m,'points'],v,SEEDS)
            if m=='stable': continue
            status=q['check']
            for i,seed in enumerate(SEEDS):
                summary.append([m,seed,status['max_val_gap'][i],status['max_test_gap'][i],status['match'][i],
                               q['archived']['A']['values'][i],q['val']['A']['values'][i],q['test']['A']['values'][i]])
        emit('class_split',['method','seed','max_validation_gap','max_test_gap','archive_match','archived_A','validation_A','test_A'],summary)
        for k,v in z['rank_test'].items():
            block('class_rank','test','local_with_background',k,v,SEEDS,'ratio' if k=='RMA' else 'points')
        for r in z['rows']:
            if r['method']=='stable':continue
            for part,stages in r['matrices'].items():
                for t,row in enumerate(stages):
                    for j,v in enumerate(row):mat.append(['class_split','fixed','123',part,r['method'],r['seed'],'local_with_background',t+1,j+1,v])
    if exists('class_readout'):
        for k,v in data('stability')['class_local'].items():record(['class_repair','fixed','local_with_background',k,'lwf','points'],v,SEEDS)
        for seed,stages in zip(SEEDS,data('class_readout')['stages']):
            for t,row in enumerate(stages):
                for k,v in enumerate(row):mat.append(['class_repair','fixed','123','corrected','lwf',seed,'local_with_background',t+1,k+1,v])
    if exists('replay'):
        for m,rows in data('replay').items():
            checks.extend([[m,v['seed'],v['latest'],v['evaluation'],v['delta']] for v in rows])
    history=data('sensitivity')
    for track,measures in history['rma'].items():
        for kind,q in measures.items():
            if kind=='sensitivity':continue
            block('rma_'+track,'fixed',kind,'initial_skill' if kind=='absolute_skill' else 'RMA',q,SEEDS,'points' if kind=='absolute_skill' else 'ratio')
    for track,measures in history['fwt'].items():
        for metric,q in measures.items():block('transfer_'+track,'fixed','logged_matrix',metric,q,SEEDS)
    for task in ['medical','ordering','repaired']:
        if not exists(task+'_matrices'):continue
        for r in data(task+'_matrices')['rows']:
            for channel,q in r['channels'].items():
                prefix=[task,r['order'],''.join(map(str,r['sequence'])),r['source'],r['method'],r['seed'],channel]
                if q['initial'] is not None:
                    for k,v in enumerate(q['initial']):mat.append(prefix+[0,k+1,v])
                for t,row in enumerate(q['matrix']):
                    for k,v in enumerate(row):mat.append(prefix+[t+1,k+1,v])
    ci=['mean','sample_sd','seed_low','seed_high','patient_low','patient_high','crossed_low','crossed_high']
    emit('scores',meta+ci,groups)
    emit('paired',meta+ci+['positive','ties','negative','omit_one_low','omit_one_high'],pairs)
    emit('seeds',meta+['seed','value'],seeds)
    emit('ranking',meta[:4]+['method','mean_rank_position','seed_first','crossed_first','omit_one_first',
                           'seed_full_ranking_match','crossed_full_ranking_match','omit_one_full_ranking_match'],ranks)
    emit('stage_scores',['track','order','sequence','source','method','seed','aggregation','stage','site_id','dice_points'],mat)
    if checks:emit('organ_archive',['method','seed','last_complete_log','replayed','difference'],checks)
if __name__=='__main__':export()
