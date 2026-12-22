"""Recompute the candidate decisions using only the public development summaries."""
from pathlib import Path
import csv,json,statistics
base=Path(__file__).resolve().parents[1]
def main():
    with (base/'results/development.csv').open() as fp:rows=list(csv.DictReader(fp))
    lock=json.loads((base/'results/choices.json').read_text())
    for key,method in [('ted','TED'),('cauaug','CauAug')]:
        rec={(int(r['seed']),r['candidate']):r for r in rows if r['method']==method}
        lower=max(70,float(rec[17,'O']['acquisition'])-5)
        def delta(seed,cid):
            return float(rec[seed,cid]['final'])-float(rec[seed,'O']['final'])
        def acquisition(seed,cid):
            return float(rec[seed,cid]['acquisition'])
        def updates(cid):
            row=rec[17,cid]
            n=int(row['batch'])
            return int(row['epochs'])*sum((i+n-1)//n for i in [168,345,166,582,704])
        candidates=[u for (s,u) in rec if s==17 and u!='O']
        assert len(candidates)<=8
        valid=[u for u in candidates if delta(17,u)>=1 and acquisition(17,u)>=lower]
        highest=max(valid,key=lambda u:delta(17,u))
        near=[u for u in valid if delta(17,highest)-delta(17,u)<1]
        shortlist={highest,max(near,key=lambda u:(acquisition(17,u),-updates(u),delta(17,u)))}
        assert shortlist=={u for (s,u) in rec if s==23 and u!='O'}
        gains={u:statistics.mean(delta(seed,u) for seed in [17,23]) for u in shortlist}
        passed=[u for u in shortlist if gains[u]>0 and acquisition(23,u)>=lower]
        close=[u for u in passed if max(gains[v] for v in passed)-gains[u]<1.]
        best=max(close,key=lambda u:(acquisition(17,u)+acquisition(23,u),-updates(u)))
        assert best==lock['selected'][key]['id']==lock['decisions'][key]['winner']
        assert abs(gains[best]-lock['decisions'][key]['candidates'][best]['mean_delta'])<1.e-8
        print(method,best,round(gains[best],3),'mean validation gain in points')
if __name__=='__main__':main()
