"""Recompute the fixed-seed analysis from anonymous aggregate matrices only."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import csv,json,statistics as st,math
from design import result,qualify
ROOT=Path(__file__).resolve().parents[1]
def load(key):return json.loads((ROOT/'summary'/key).read_text())
names={'sgd':'SGD','ewc':'Online EWC','er':'ER'}
units={'A-Dice':'%','BWTR':'%','BWT':'pp','Initial':'%','Future':'%','FWT':'pp','E-FWT':'pp'}
def score(ch,seq):
    # Rows are chronological. Input columns always have fixed scanner identity.
    order=[index-1 for index in seq]
    assert len(set(order))==6 and set(order)==set(range(6))
    m=ch['matrix'];z=ch['initial']
    assert len(m)==6 and all(len(t)==6 for t in m) and len(z)==6
    assert all(0<=v<=100 for y in [z]+m for v in y)
    init=[m[i][v]for i,v in enumerate(order)]
    final=[m[-1][v]for v in order]
    assert min(init[:-1])>0
    delta=[final[i]-init[i]for i in range(5)]
    unseen=[(i,order[j])for j in range(1,6)for i in range(j)]
    out={'A-Dice':st.mean(final),'Initial':st.mean(init),
        'BWT':st.mean(delta),'BWTR':100*st.mean(d/v for d,v in zip(delta,init[:5])),
        'Future':st.mean(m[i][k]for i,k in unseen),
        'FWT':st.mean(m[j-1][order[j]]-z[order[j]]for j in range(1,6)),
        'E-FWT':st.mean(m[i][k]-z[k]for i,k in unseen)}
    # Independent alignment by lookup of the stage that first saw a physical site.
    left=[k for k in range(6)if k!=order[-1]]
    base={v:m[order.index(v)][v]for v in left}
    assert abs(out['A-Dice']-sum(m[-1])/6)<1e-8
    assert abs(out['BWTR']-20*sum(m[5][k]/base[k]-1 for k in left))<1e-8
    assert abs(out['A-Dice']-(out['Initial']+5*out['BWT']/6))<1e-8
    return out
def aggregate(z):
    assert len(z)==10
    without=[st.stdev(z[:i]+z[i+2:])for i in range(0,10,2)]
    return {'mean':st.mean(z),'sample_sd':st.stdev(z),'min':min(z),'max':max(z),'range':max(z)-min(z),
            'pair_omission_min_sd':min(without),'pair_omission_max_sd':max(without)}
def fmt(z):return f'{z:.2f}'
def csvout(name,arr):
    p=ROOT/'tables'/(name+'.csv')
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(arr[0]))
        w.writeheader()
        for row in arr:w.writerow({k:round(v,9)if isinstance(v,float) else v for k,v in row.items()})
def validate_design():
    assert len(result)==len(set(result))==10 and qualify(result)
    pos=[Counter(c[i]for c in result)for i in range(6)]
    trans=Counter((x,y)for c in result for x,y in zip(c,c[1:]))
    assert len(trans)==30 and sum(trans.values())==50
    for a,b in combinations('123456',2):assert sum(s.index(a)<s.index(b)for s in result)==5
    design=[]
    for order,seq in zip('ABCDEFGHIJ',result):
        design.append(dict(order=order,sequence=seq,seed=1,source='same_engine_prior'if order in 'BC'else 'additional'))
    return design
def make():
    (ROOT/'tables').mkdir(exist_ok=True)
    design=validate_design()
    rows=load('matrices.json')['rows']
    audit=load('verification.json')
    assert len(rows)==30 and audit['new_sequences']==24 and audit['reused_sequences']==6
    assert audit['largest_delta_pp']<.001 and audit['reused_checks']==504
    assert audit['logical_stages']==144 and audit['fitted_stages']==136
    assert audit['total_stage_site_cells']==1080 and audit['finished']-audit['start']<86400
    one={};per=[];overall=[];contrast=[];positions=[];removed=[]
    for x in rows:
        label=x['order'];m=x['method']
        assert x['seed']==1 and m in names and label in 'ABCDEFGHIJ'
        assert x['source']==('reuse' if label in 'BC' else 'fit')
        assert ''.join(map(str,x['sequence']))==result[ord(label)-65]
        for chan in ['legacy','case']:
            k=(chan,label,m);assert k not in one
            z=score(x['channels'][chan],x['sequence'])
            one[k]=z
            per.append(dict(order=label,sequence=''.join(map(str,x['sequence'])),seed=1,method=names[m],evaluation=chan,**z))
    assert len(one)==60
    for chan in ['legacy','case']:
        for metric,unit in units.items():
            vals={m:[one[chan,i,m][metric]for i in 'ABCDEFGHIJ']for m in names}
            for m in names:
                v=vals[m]
                wins=sum(all(a>=vals[c][i]for c in names if c!=m)for i,a in enumerate(v))
                overall.append(dict(evaluation=chan,metric=metric,unit=unit,method=names[m],orders=10,**aggregate(v),highest_or_tied= wins))
                for i in range(0,10,2):
                    subset=v[:i]+v[i+2:]
                    removed.append(dict(evaluation=chan,metric=metric,method=names[m],omitted='ABCDEFGHIJ'[i:i+2],mean=st.mean(subset),sd=st.stdev(subset)))
            for a,b in [('ewc','sgd'),('er','sgd'),('er','ewc')]:
                q=[s-t for s,t in zip(vals[a],vals[b])]
                contrast.append(dict(evaluation=chan,metric=metric,first=names[a],second=names[b],unit='pp',
                                     positive=sum(y>0 for y in q),negative=sum(y<0 for y in q),zero=sum(y==0 for y in q),**aggregate(q)))
    csvout('design',design);csvout('scores',per);csvout('dispersion',overall)
    csvout('paired',contrast);csvout('pair_omission',removed)
    cols=['A-Dice','BWTR']
    summ={(x['evaluation'],x['method'],x['metric']):x for x in overall}
    def values(m,metric,ch='legacy'):return summ[ch,names[m],metric]
    lines=['# Domain-CL 十种任务顺序的固定种子对照','',
           '每种方法的十条序列都使用 seed 1。保持同一划分、训练模型、域内采样、更新次数和末轮选模规则。顺序 B 和 C 来自同一执行器的既有记录，使用阶段权重重新读出。其余八种顺序全量补训。','',
           '## 顺序间波动','',
           '表中的 ± 为十个顺序之间的样本标准差，单位为百分点。A-Dice 是每个体积内前景与背景 Dice 的均值，先平均同域病例，再平均六域。BWTR 在前五个域分别计算末阶段相对初学时的变化，再取均值。均值反映总体水平，标准差反映这十个顺序之间的波动。','',
           '| 方法 | A-Dice (%) | 最低至最高 | BWTR (%) | 最低至最高 | BWT (pp) | 前景 A-Dice (%) |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    def pm(q):return f"{q['mean']:.2f} ± {q['sample_sd']:.2f}"
    def lim(q):return f"{q['min']:.2f} 至 {q['max']:.2f}"
    for m in names:
        a0=values(m,'A-Dice');b0=values(m,'BWTR')
        lines.append(f"| {names[m]} | {pm(a0)} | {lim(a0)} | {pm(b0)} | {lim(b0)} | {pm(values(m,'BWT'))} | {pm(values(m,'A-Dice','case'))} |")
    # Calculate observations after the full tables have been written.
    ranking=next(x for x in contrast if x['metric']=='A-Dice' and x['evaluation']=='legacy' and x['first']=='Online EWC' and x['second']=='SGD')
    lines+=['','## 固定种子下的观察','']
    for m in names:
        wins=[values(m,metric)['highest_or_tied']for metric in cols]
        spread=values(m,'A-Dice')['range']
        lines.append(f"- {names[m]} 的 A-Dice 和 BWTR 分别有 {wins[0]} 次和 {wins[1]} 次在同序比较中排第一（含并列）。A-Dice 的极差为 {spread:.2f} 个百分点。")
    lines.append(f"- Online EWC 的 A-Dice 在 {ranking['positive']} 种顺序高于 SGD，在 {ranking['negative']} 种顺序低于 SGD。同序差值从 {ranking['min']:+.2f} 到 {ranking['max']:+.2f} 个百分点。")
    for chan,scope in [('legacy','前景和背景平均'),('case','仅前景')]:
        best={names[m]for m in names if all(values(m,k,chan)['sample_sd']==min(values(p,k,chan)['sample_sd']for p in names)for k in cols)}
        for cut in ['AB','CD','EF','GH','IJ']:
            for metric in cols:
                group={r['method']:r['sd']for r in removed if r['omitted']==cut and r['evaluation']==chan and r['metric']==metric}
                assert len(group)==3
                best.intersection_update({name for name,sd in group.items()if sd==min(group.values())})
        winner='、'.join(sorted(best))if best else '没有同一方法'
        lines.append(f"- {scope}时，{winner} 在全部十序以及逐一剔除一对逆序的五次检查中，两个指标的顺序间标准差始终最小。")
    lines+=['','上述观察限于本次十种任务顺序和一个训练种子。']
    lines+=['','## 每个顺序的结果','',
            '列 3–5 为 A-Dice，列 6–8 为 BWTR，均为百分数。中心编号 1 到 6 依次为 BIDMC、HK、ISBI、UCL、ISBI_1.5、I2CVB。','',
            '| 编号 | 次序 | SGD | EWC | ER | SGD | EWC | ER |','| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for i,t in enumerate(design):
        row=[fmt(one['legacy',t['order'],k][v])for v in cols for k in names]
        lines.append('| '+' | '.join([t['order'],t['sequence']]+row)+' |')
    lines+=['','## 比较范围','',
            '前后次序均衡，十个排列构成五对逆序。每个中心在每个位置出现 1 或 2 次。每一对不同中心各有 5 次先于对方。两种顺序的其他 seed 仅用于原来的附加核验。不能用一次固定种子估计种子间的误差，也不能由这十个顺序推断全部 720 个排列。','',
            '在逐一去掉一对逆序后重算剩余 8 种顺序的标准差，作为描述性敏感性检查。差值按相同顺序配对，无显著性检验。','',
            f"新训练 24 条，共 144 个逻辑阶段，其中 8 个 EWC 首域沿用同序 SGD 首域权重后再估计 Fisher，实际拟合 136 个阶段。另有 6 条旧序列。共复核 1,080 个阶段与物理域组合，原两序的 504 个聚合读数含初始化和两种评价口径，最大差为 {audit['largest_delta_pp']:.6g} 个百分点。",'',
            '[协议](协议.md) · [顺序](tables/design.csv) · [分数](tables/scores.csv) · [波动](tables/dispersion.csv) · [同序差值](tables/paired.csv) · [逆序对敏感性](tables/pair_omission.csv)']
    (ROOT/'结果.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[8:13]))
    return one
if __name__=='__main__':make()
