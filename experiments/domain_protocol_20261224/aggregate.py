"""Print the locked metrics and derive matched site- and seed-level changes."""
from pathlib import Path
import json, csv, statistics as st
import prepare
here=Path(__file__).resolve().parent
read=lambda name: json.loads((here/name).read_text())
form=read('results/summary.json')
def write(name,keys,data):
    with (here/'results'/name).open('w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(keys)
        w.writerows(data)
if __name__=='__main__':
    print(prepare.report())
    labels=['BIDMC','HK','ISBI','UCL','ISBI_1.5','I2CVB']
    paper=read('results/tables.json')
    stages=[];stats=[];by_seed=[];dev=[];trans=[]
    for key,entry in form['methods'].items():
        cfg=form['choices'][key]
        totals={};array=[]
        for s in range(1,6):
            row=read('results/'+key+'_'+str(s)+'.test.json')['values'][cfg['mode']]
            a=row['matrix']
            array.append(a)
            assert row['eligible']==5
            for i,site in enumerate(labels):
                stages.append([key,s,site,a[i][i],a[4][i],a[5][i],a[5][i]-a[i][i]])
            before=st.mean(a[4][:5]);after=st.mean(a[5][:5])
            by_seed.append([key,s,row['final'],row['BWTR'],row['RMA'],row['E_FWT'],row['acquisition'],before,after,after-before])
            for name in ['final','BWTR','RMA','E_FWT','acquisition']:
                totals.setdefault(name,[]).append(row[name])
            for i in range(1,6):
                prev=st.mean(a[i-1][:i]);now=st.mean(a[i][:i])
                trans.append([key,s,labels[i],prev,now,now-prev])
        assert abs(st.mean(totals['final'])-paper[key]['average'][0])<1e-7
        for name,a in totals.items():stats.append([key,name,len(a),st.mean(a),st.stdev(a)])
        for f in sorted((here/'results').glob(key+'_*.val.json')):
            r=json.loads(f.read_text())
            for mode,x in r['values'].items():
                dev.append([key,r['config']['variant'],r['seed'],mode,x['final'],x['acquisition']])
    for s,delta in enumerate(paper['paired']['delta']):
        expected=form['methods']['cauaug']['final']['seeds'][s]-form['methods']['ted']['final']['seeds'][s]
        assert abs(expected-delta)<1e-7
    write('summary.csv',['method','metric','n','mean','sample_sd'],stats)
    write('stage.csv',['method','seed','site','acquisition','after_site5','after_site6','final_minus_acquisition'],stages)
    write('seed.csv',['method','seed','A_Dice','BWTR','RMA','E_FWT','acquisition','first5_after5','first5_after6','last_change'],by_seed)
    write('development.csv',['method','variant','seed','bn','final','acquisition'],dev)
    write('transitions.csv',['method','seed','new_site','previous_before','previous_after','change'],trans)
