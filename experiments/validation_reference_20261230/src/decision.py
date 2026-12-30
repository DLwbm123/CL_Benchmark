"""Evaluate the two-stream validation criterion before scoring follow-up endpoints."""
import jobs as J
from pathlib import Path as P
import time,statistics
def lock(initial):
    assert J.FOLLOWUP and J.COUNT==10 and all(J.valid(i)for i in J.INDICES)
    if P('state/locked.json').exists():return
    picks=[]
    for k in (50,65):
        bv=[J.read(initial / J.done(i).name)['best_val']for i in range(k,k+5)]
        cv=[J.read(J.done(i))['best_val']for i in range(k,k+5)]
        a,b=statistics.mean(bv),statistics.mean(cv)
        picks.append(dict(start=k,mean_b=a,mean_c=b,min_b=min(bv),min_c=min(cv),
                          passed=b>=a and min(cv)>min(bv)))
    J.dump('state/locked.json',dict(count=10,time=time.time(),epoch=150,picks=picks,
           passed=all(row['passed']for row in picks)))
if __name__=='__main__':lock(P('initial_state'))
