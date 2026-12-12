"""Check the original three-way comparison and derive the routing error table."""
from pathlib import Path
import statistics as st
import json
import io
import contextlib
def read(name):
    return json.loads(Path(name).read_text())
def fmt(a):
    return f'{st.mean(a)*100:.2f} ± {st.stdev(a)*100:.2f}'
def build():
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        exec(Path('tables.py').read_text(),{})
    names=['SGD','Online EWC','ER','DAN','CIT Organ','SAM + LoRA']
    table=['| 方法 | 距离 | 左房召回 | 前列腺召回 | 肝脏召回 | 脑肿瘤召回 | 末任务预测占比 |','|---|---|---:|---:|---:|---:|---:|']
    maxerr=0.
    count=0
    for idx,name in enumerate(names):
        runs=[read(f'r{idx}_{i}.json') for i in range(1,6)]
        for r in runs:
            assert len(r['stages'])==4
            for t,z in enumerate(r['stages']):
                assert z['n_train']==[25,7,17,45][t] and len(z['rescored'])==len(z['reference'])==t+1
                errs=[abs(a-b) for a,b in zip(z['rescored'],z['reference'])]
                count+=len(errs)
                maxerr=max([maxerr]+errs)
                for key in ('cosine','mahalanobis'):
                    row=z[key]
                    assert sum(map(sum,row['confusion']))==[10,14,21,51][t]
                    assert all(0<=v<=o+1.e-12 for v,o in zip(row['dice'],z['oracle']['dice']))
                    if t<3:
                        assert [s['n_ood'] for s in row['future']]==[10,4,7,30][t+1:]
                    else:assert 'ood' not in row
        for key,label in [('cosine','余弦'),('mahalanobis','马氏')]:
            cases=[r['stages'][-1][key] for r in runs]
            rec=[fmt([x['recall'][j] for x in cases]) for j in range(4)]
            last=fmt([sum(a[-1] for a in x['confusion'])/51 for x in cases])
            table.append('| '+' | '.join([name,label,*rec,last])+' |')
    assert count==300 and maxerr<=.001
    return buf.getvalue().strip()+'\n\n## 末阶段选头分布 (%)\n\n'+'\n'.join(table)+'\n',count,maxerr
if __name__=='__main__':
    tables,count,err=build()
    Path('分项表.md').write_text('# 任务识别与分割结果明细\n\n五个训练 seed 的均值 ± 样本标准差。配对差为路由减真实任务 ID。OOD 按前三阶段等权平均。\n\n'+tables)
    print('comparisons',count,'maximum error',err)
