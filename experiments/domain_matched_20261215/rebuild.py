"""Rebuild the budget-matched report with Python 3.11+. No medical images required."""
from pathlib import Path
from statistics import mean,stdev
import math,json,csv
ROOT=Path.cwd()
OUT=ROOT/'tables'
OUT.mkdir(exist_ok=True)
NAMES={'R0':'ResUNet 顺序微调','R1':'ResUNet + ER','D3':'SAM + LoRA','D4':'SAM + LoRA + ER'}
KEYS=('A-Dice','BWT','BWTR','initial','old_initial','old_final','future','E-FWT')
CONTRASTS={'R1-R0':{'R1':1,'R0':-1},'D4-D3':{'D4':1,'D3':-1},
           'D3-R0':{'D3':1,'R0':-1},'D4-R1':{'D4':1,'R1':-1},
           'gain_difference':{'D4':1,'D3':-1,'R1':-1,'R0':1}}
LABELS=['ResUNet 内加 ER','SAM + LoRA 内加 ER','无回放时 SAM 减 ResUNet',
        '有回放时 SAM 减 ResUNet','ER 增益之差（SAM 减 ResUNet）']
SEEDS=tuple(range(1,6))
def write(name,cols,body):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(cols)
        for row in body:
            assert len(row)==len(cols)
            out.writerow([round(v,9) if isinstance(v,float) else v for v in row])
def tab(cols,body):
    lines=['| '+' | '.join(cols)+' |','|:---|'+'---:|'*(len(cols)-1)]
    for row in body:
        assert len(row)==len(cols)
        lines.append('| '+' | '.join(map(str,row))+' |')
    return '\n'.join(lines)
def check(a,b):
    assert math.isclose(a,b,abs_tol=1.e-7,rel_tol=0),(a,b)
def scores(records,k):
    return [z['metrics'][k] for z in records if z['metrics'][k] is not None]
def avg(x):
    if not x:return '缺失'
    if len(x)==1:return f'{x[0]:.2f} (n=1)'
    return f'{mean(x):.2f} ± {stdev(x):.2f}'+('' if len(x)==5 else f' (n={len(x)})')
def bounds(pair):
    return ' 至 '.join(f'{q:.2f}' for q in pair)
def compare(r):
    m=r['matrix'];v=r['metrics']
    assert len(m)==7 and all(len(row)==6 for row in m)
    assert all(0<=s<=100 for row in m for s in row)
    diag=[m[j+1][j] for j in range(6)]
    check(mean(m[6]),v['A-Dice']);check(mean(diag),v['initial'])
    check(mean(m[6][:5]),v['old_final']);check(mean(diag[:5]),v['old_initial'])
    check(v['old_final']-v['old_initial'],v['BWT'])
    if min(diag[:5])>0:check(100*mean(m[-1][j]/diag[j]-1 for j in range(5)),v['BWTR'])
    else:assert v['BWTR'] is None
    check(mean(m[t][j]for t in range(1,6) for j in range(t,6)),v['future'])
    check(mean(m[t][j]-m[0][j]for t in range(1,6) for j in range(t,6)),v['E-FWT'])

def audit(train):
    assert [(r['seed'],r['arm'],r['stage'])for r in train]==[(i,k,t)for i in SEEDS for k,t in
        [('S',1)]+[(a,j) for a in ['R0','R1'] for j in range(2,7)]]
    for r in train:
        assert 1<=r['selected_epoch']<=50
        assert r['steps']==50*math.ceil(r['train_slices']/8)
        assert r['current']==50*r['train_slices'] and r['params']==2915808
        assert r['selected_bn']==r['start_bn']+r['selected_epoch']*math.ceil(r['train_slices']/8)
        assert 0<=r['val']<=1 and abs(r['val']-r['validated'])<1.e-6
        assert r['replay']==(r['steps']*8 if r['arm']=='R1' else 0)
    assert sum(r['steps']for r in train)==131500 and sum(r['replay']for r in train)==482000
    keys=['seed','arm','stage','name','train_slices','val_slices','selected_epoch','val','validated',
          'steps','current','replay','old_draws','params','selected_bn','start_bn','elapsed_seconds','peak_mib']
    write('training',keys,[[r[k] for k in keys]for r in train])
    write('replay',['seed','stage','draws','old_domain_draws','same_domain_draws','unique_prior_slices_by_origin'],
          [[r['seed'],r['stage'],r['replay'],r['old_draws'],r['replay']-r['old_draws'],'/'.join(map(str,r['origins']))]
           for r in train if r['arm']=='R1'])
def main():
    data=json.loads((ROOT/'totals.json').read_text(encoding='utf-8'))
    assert data['complete'] and data['test_counts']==[8,8,5,4,3,3] and data['resamples']==20000
    domains=data['domains'];train=data['training']
    assert domains==['ISBI','ISBI_1.5','I2CVB','UCL','BIDMC','HK']
    assert data['verified_test_volumes']==31
    audit(train)
    arms=data['arms'];u=data['uncertainty']
    assert set(arms)==set(NAMES)
    summary=[];seeds=[];stages=[];diffs=[];cells=[]
    for key in NAMES:
        group=arms[key]
        assert [r['seed']for r in group]==list(SEEDS)
        for r in group:
            compare(r)
            v=r['metrics']
            check(v['A-Dice'],u[key]['per_seed'][r['seed']-1])
            seeds.append([key,r['seed'],*[v[k]for k in KEYS]])
            stages.extend([key,r['seed'],t,*row]for t,row in enumerate(r['matrix']))
        for k in KEYS:
            x=scores(group,k)
            summary.append([key,k,len(x),mean(x) if x else None,stdev(x) if len(x)>1 else None,
                            *(u[key]['interval'] if k=='A-Dice' else [None,None])])
        for j,domain in enumerate(domains):
            first=[z['matrix'][j+1][j] for z in group];last=[z['matrix'][-1][j]for z in group]
            cells.append([key,domain,data['test_counts'][j],mean(first),stdev(first),mean(last),stdev(last),mean(last)-mean(first)])
    write('summary',['arm','metric','n','mean','sample_sd','p025','p975'],summary)
    write('seeds',['arm','seed',*KEYS],seeds)
    write('matrix',['arm','seed','stage',*domains],stages)
    write('domains',['arm','domain','n_test','initial','initial_sd','final','final_sd','change'],cells)
    rows=[]
    for (key,weights),label in zip(CONTRASTS.items(),LABELS):
        parts={}
        for metric in ('A-Dice','BWT','initial','old_initial','old_final','future','E-FWT'):
            x=[sum(arms[k][s]['metrics'][metric]*w for k,w in weights.items())for s in range(5)]
            parts[metric]=mean(x)
            interval=u[key]['interval'] if metric=='A-Dice' else [None,None]
            if metric=='A-Dice':
                assert len(u[key]['per_seed'])==5
                for v,w in zip(x,u[key]['per_seed']):check(v,w)
                wins=sum(v>0 for v in x)
            diffs.append([key,metric,*x,mean(x),stdev(x),sum(v>0 for v in x),*interval])
        rows.append([label,f"{parts['A-Dice']:+.2f}",bounds(u[key]['interval']),f'{wins}/5',
                     f"{parts['old_initial']:+.2f}",f"{parts['old_final']:+.2f}",f"{parts['BWT']:+.2f}"])
    write('contrasts',['contrast','metric','s1','s2','s3','s4','s5','delta','sd','positive','p025','p975'],diffs)
    def series(k,metric='A-Dice'):
        return scores(arms[k],metric)
    def delta(k):return mean(u[k]['per_seed'])
    def finals(k,j):
        return mean(z['matrix'][-1][j] for z in arms[k])
    total_old=sum(r['old_draws'] for r in train)
    chunks=['# 六域前列腺分割的等轮次、等选模规则对照',
        f"**ResUNet 顺序微调**的最终前景 A-Dice 为 **{avg(series('R0'))}%**，"
        f"**ResUNet + ER** 为 **{avg(series('R1'))}%**。五个配对种子的 ER 平均差为 {delta('R1-R0'):+.2f} 个百分点。"
        f"同一域顺序下，已有 SAM + LoRA 的对应差值为 {delta('D4-D3'):+.2f} 个百分点。",
        '[固定协议](协议.md) · [复算说明](README.md) · [完整汇总](tables/summary.csv) · [逐种子记录](tables/seeds.csv) · [配对差值](tables/contrasts.csv)',
        '## 四组的最终表现',
        '两组 ResUNet 在本轮训练。两组 SAM 使用原始无框测试记录。四组均使用相同的六域顺序和患者划分，每域训练 50 轮，选择当前域验证前景 Dice 首次达到最高值的模型，下一域从该权重开始。不使用测试域编号、人工提示或测试标签选模。',
        tab(['配置','前景 A-Dice','95% 区间','BWT','BWTR','初学 Dice','未来域 Dice','E-FWT'],
          [[label,avg(series(k)),bounds(u[k]['interval']),*[avg(series(k,m))for m in ('BWT','BWTR','initial','future','E-FWT')]]
           for k,label in NAMES.items()]),
        '表中均值 ± 样本标准差来自五个训练种子。Dice 和 BWTR 为百分数，绝对变化为百分点。前景体积 Dice 对每位患者单独计算，先在域内平均，再对六域等权。初学 Dice 为各域刚学完时的平均值。BWT 计算前五域最终减初学的均值。BWTR 先按初学值归一化，若分母为零则该种子不参与相对指标并注明有效数。未来域 Dice 对 15 个未来域单元等权，E-FWT 对每个单元减去各模型自身未训练时的对应测试分数。',
        '## 回放收益和跨模型差异',
        tab(['差值方向','A-Dice 差','95% 区间','正差种子','前五域初学差','前五域最终差','BWT 差'],rows),
        '正差种子列按最终 A-Dice 计算。正的 BWT 差表示回溯迁移量更高，需结合前五域初学与最终分数一起判断。最后一行计算两组回放收益之差。所有区间均基于 20,000 次训练种子与域内患者配对重采样，随机种子 20261215，报告 2.5% 和 97.5% 分位数。同一病例的多次预测不作为独立患者。此分析固定六个域和到达次序。',
        '## 末阶段的逐域表现',
        tab(['测试域','病例','ResUNet','ResUNet + ER','SAM + LoRA','SAM + LoRA + ER','ResUNet 的 ER 差','SAM 的 ER 差'],
           [[name,data['test_counts'][j],*[f'{finals(k,j):.2f}'for k in NAMES],
             f"{finals('R1',j)-finals('R0',j):+.2f}",f"{finals('D4',j)-finals('D3',j):+.2f}"]
             for j,name in enumerate(domains)]),
        '## 结果解读',
        f"在这条固定序列上，ResUNet 加入 ER 后，前五个域刚学完时的平均分低了 "
        f"{mean(series('R0','old_initial'))-mean(series('R1','old_initial')):.2f} 个百分点，六域全部学完后，前五域的平均分反而高了 "
        f"{mean(series('R1','old_final'))-mean(series('R0','old_final')):.2f} 个百分点。"
        f"回放对旧域保持有帮助，但收益因域而异。I2CVB 的最终变化为 {finals('R1',2)-finals('R0',2):+.2f} 个百分点，"
        f"首域 ISBI 为 {finals('R1',0)-finals('R0',0):+.2f} 个百分点，末域 HK 为 {finals('R1',5)-finals('R0',5):+.2f} 个百分点。",
        f"两个模型的五个种子均在加入 ER 后取得更高的最终 A-Dice。SAM 的增益区间包含零，"
        f"提示在这些病例和种子上的增益大小仍不确定。ResUNet 的平均回放增益比 SAM 多 "
        f"{-delta('gain_difference'):.2f} 个百分点。无回放和有回放时，SAM 的平均最终分数均较高，"
        "这一差距同时涉及初学能力和旧域保持。",
        '## 与历史结果的关系',
        '在[同一顺序的 150 轮实验](../benchmark_checks_20261212/结果.md)中，356412 顺序下 ResUNet 顺序微调与 ER 的前景 A-Dice 分别为 49.73 ± 2.78% 和 53.91 ± 1.23%。本轮两组仍然是 ER 更高。两次实验的每域训练轮数、学习率衰减时点、随机流和选模规则都不同，无法单独估计缩短训练的影响。这里仅比较前景列，旧表中含背景的 A-Dice 不能与本轮分数直接对照。',
        '## 训练与测试核对',
        f"每个种子下两组 ResUNet 共用首域。十条完整训练轨迹包含 55 个实际训练阶段，共 2,750 轮、131,500 次模型更新。所有阶段从选中的验证权重重新计算分数，最大绝对差为 {max(abs(z['val']-z['validated'])for z in train):.6g}（0–1）。每条轨迹分别测试初始和六个阶段的模型，共 420 个新测试单元。前两行独立读出的最大差值为 {data['anchor_max_gap']['R1']:.6g} 个百分点。",
        f"回放池容量 32 张切片。从第二域开始每步额外回放 8 张切片。五个种子共抽取 482,000 次，其中 {total_old:,} 次来自先前域，占 {100*total_old/482000:.2f}%。余下来自已进入回放池的当前域切片。25 个增量阶段的回放次数及各来源域累计去重旧切片数与 SAM 回放记录一致。",
        '## 解释边界',
        '本次对齐每域轮数、当前样本数、优化更新次数、验证选模方式、前景评分和回放协议。ResUNet 使用随机初始化、原单通道数据、交叉熵与 SGD。SAM 使用预训练权重、三通道归一化输入、二元交叉熵与 AdamW。相同更新次数下，ER 使用额外切片，模型计算量也不同。跨模型差异描述完整训练流程，无法直接归因于预训练或某一模块。历史 150 轮末轮选模的结果单独保留。']
    (ROOT/'结果.md').write_text('\n\n'.join(chunks)+'\n',encoding='utf-8')
    print('Checked 55 training stages, 420 new test cells, four groups and five paired contrasts.')
if __name__=='__main__':main()
