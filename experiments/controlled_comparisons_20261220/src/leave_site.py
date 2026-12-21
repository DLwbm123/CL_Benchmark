"""Sensitivity of reported endpoints to scoring UCL. Does not remove UCL from training."""
from pathlib import Path as P
import csv,statistics as st,collections,sys
def read(folder,name):
    with (folder/(name+'.csv')).open(encoding='utf-8-sig') as h:return list(csv.DictReader(h))
def summarize(folder):
    tasks=collections.defaultdict(list)
    for t in read(folder,'tasks'):
        if t['scenario'] not in ['domain','organ'] or t['method'] in ('Joint','TED','CauAug'):continue
        tasks[t['scenario'],t['method'],int(t['seed'])].append(t)
    future=collections.defaultdict(list)
    for f in read(folder,'future'):
        if f['method'] not in ('TED','CauAug'):future[f['method'],int(f['seed'])].append(f)
    official={(r['scenario'],r['method'],int(r['seed'])):r for r in read(folder,'metrics') if r['scenario'] in ('domain','organ') and r['method'] not in ('TED','CauAug','Joint')}
    out=collections.defaultdict(list)
    for (q,m,s),vals in tasks.items():
        ref=official[q,m,s]
        ucl=4 if q=='domain' else 2
        n=6 if q=='domain' else 4
        assert len(vals)==n
        for omit in [False,True]:
            rows=[r for r in vals if not omit or int(r['task'])!=ucl]
            result=dict(A_Dice=st.mean(float(r['final']) for r in rows),
                        BWTR=100*st.mean(float(r['final'])/float(r['acquisition'])-1 for r in rows if int(r['task'])<n and float(r['acquisition'])>0),
                        RMA=st.mean(float(r['acquisition'])/float(r['independent']) for r in rows if int(r['task'])>1))
            if q=='domain':
                assert len(future[m,s])==15
                result['E_FWT']=st.mean(float(r['future'])-float(r['initial']) for r in future[m,s] if not omit or int(r['target'])!=ucl)
            for k,v in result.items():
                if not omit:assert abs(v-float(ref[k]))<1e-5,(q,m,s,k,v,ref[k])
                out[q,m,k,omit].append(v)
    result=[]
    for (q,m,k,omit),vals in sorted(out.items()):
        if omit:continue
        alt=out[q,m,k,True]
        assert len(vals)==len(alt)==5
        result.append(dict(setting=q,method=m,endpoint=k,seeds=5,full_mean=st.mean(vals),full_sd=st.stdev(vals),
                           omit_UCL_mean=st.mean(alt),omit_UCL_sd=st.stdev(alt),delta=st.mean(alt)-st.mean(vals)))
    return result
if __name__=='__main__':
    results=summarize(P(sys.argv[1]))
    with P(sys.argv[2]).open('w',newline='') as g:
        writer=csv.DictWriter(g,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
