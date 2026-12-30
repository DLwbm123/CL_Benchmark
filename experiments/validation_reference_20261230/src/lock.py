from pathlib import Path as P
import time
import jobs as J
assert not J.FOLLOWUP
assert all(J.valid(i)for i in range(80))
if not P('state/locked.json').exists():
    import statistics
    picks=[]
    for k in range(8):
        av=[statistics.mean(J.read(J.done(j))['best_val']for j in range(off+5*k,off+5*k+5)) for off in (0,40)]
        picks.append(dict(task_index=k,mean_val=av,recipe='B' if av[1]>av[0] else 'A'))
    J.dump('state/locked.json',dict(count=80,time=time.time(),epoch=150,picks=picks))
