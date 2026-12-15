"""Enumerate the balanced design without reading any model or result."""

import itertools,collections
def qualify(orders):
 adj=collections.Counter((x,y) for o0 in orders for x,y in zip(o0,o0[1:]))
 pos=collections.Counter((x,i)for o0 in orders for i,x in enumerate(o0))
 return min(adj.values())>=1 and max(adj.values())<=2 and len(adj)==30 and len(pos)==36 and min(pos.values())>=1 and max(pos.values())<=2
def expand(base0):
 return [i for c0 in base0 for i in (c0,c0[::-1])]
def codes(o0):
 return {tuple(sorted((x,y))) for x,y in zip(o0,o0[1:])}|{(min(j,5-j)+7,x)for j,x in enumerate(o0)}
anchor=['123456','356412']
pool0=sorted(''.join(p) for p in itertools.permutations('123456') if p[0]<p[-1])
def valids():
 c0,c1=[codes(s) for s in anchor]
 taken=c0&c1
 pool=[(p,codes(p))for p in pool0 if p not in anchor and not (codes(p)&taken)]
 allp=c0|c1
 for i,(p,u)in enumerate(pool):
    t=taken|(u&allp)
    for j,(q,v)in enumerate(pool[i+1:],i+1):
        if t&v:continue
        z=t|((u|allp)&v)
        for r,jj in pool[j+1:]:
            if z&jj or len(allp|u|v|jj)!=33:continue
            yield anchor+[p,q,r]
def dist(x,y):return sum((x.index(a)<x.index(b))!=(y.index(a)<y.index(b)) for a,b in itertools.combinations('123456',2))
def spread(sets):
 return sorted(min(dist(x,y),15-dist(x,y)) for x,y in itertools.combinations(sets,2))
allok=list(valids())
if allok:
 chosen=max(allok,key=spread)
 result=expand(chosen)
 assert qualify(result)
 print('designs',len(allok),result,spread(chosen))
else:print('None')

assert result==["123456","654321","356412","214653","163542","245361","362514","415263","431625","526134"]
