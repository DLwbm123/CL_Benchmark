"""Summarize archived binary voxel counts. No images or patient-level output."""
from pathlib import Path
from statistics import mean
import json
def rd(path):
    return json.loads(Path(path).read_text())
def per_site(cases):
    assert [len(site) for site in cases]==[3,3,8,4,8,5]
    sites=[]
    for site in cases:
        assert all(0<=a<=min(b,c) and c>0 and b+c-a<=n for a,b,c,n in site)
        tp,pr,gt,n=map(sum,zip(*site))
        sites.append(dict(fg=mean(200*a/(b+c) for a,b,c,_ in site),
                        fg_bg=mean(100*a/(b+c)+100*(n+a-b-c)/(2*n-b-c) for a,b,c,n in site),
                        recall=mean(100*a/c for a,b,c,_ in site),
                        volume=mean(b/c for _,b,c,_ in site),
                        under=mean(100*(b<c) for _,b,c,_ in site),
                        fp_gt=mean(100*(b-a)/c for a,b,c,_ in site),
                        fn_gt=mean(100*(c-a)/c for a,b,c,_ in site),
                        micro_precision=100*tp/pr if pr else None))
    return sites
def compare(path):
    out={}
    lock=rd(path/'state/locked.json')
    for m in ('ted','cauaug'):
        v=lock['choices'][m]['variant']
        for role,d in [('common',path),('previous',path.parent/'20261221_03')]:
            rows=[]
            for s in range(1,6):
                r=rd(d/f'results/{m}_{s}.test.json')
                if role=='common':
                    assert r['config']==lock['choices'][m]
                    scores=r['values']['slice']
                    series=rd(d/f'private/{m}_{v}_{s}.test.json')['stages']['slice']
                else:
                    scores=r
                    series=rd(d/f'private/{m}_{s}.test.json')['stages']
                sites=[per_site(cases) for cases in series]
                assert all(abs(sites[i][j]['fg']-scores['matrix'][i][j])<1e-6 for i in range(6) for j in range(6))
                rows.append(sites)
            out[m+'_'+role]=[[{key:mean(r[i][j][key] for r in rows) if all(r[i][j][key]!=None for r in rows) else None for key in rows[0][i][j]} for j in range(6)] for i in range(6)]
    return out
if __name__=='__main__':
    print(json.dumps(compare(Path.cwd()),allow_nan=False))
