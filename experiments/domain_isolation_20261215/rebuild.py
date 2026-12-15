"""Recreate the tables and the report from the public aggregates. Run in this directory."""
from pathlib import Path
from statistics import mean,stdev
import math,json,csv
ROOT=Path.cwd()
OUT=ROOT/'tables'
OUT.mkdir(exist_ok=True)
ARMS={'D3':'共享 LoRA','D4':'LoRA + ER','D5':'LoRA + EWC','D6':'LoRA 累积扩展','B':'独立 LoRA 和分割头'}
KEYS=('A-Dice','BWT','BWTR','initial','old_initial','old_final')
SEEDS=list(range(1,6))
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
    return [z['metrics'][k] for z in records]
def avg(x):
    return f'{mean(x):.2f} ± {stdev(x):.2f}'
def bounds(pair):
    return ' 至 '.join(f'{q:.2f}' for q in pair)
def main():
    data=json.loads((ROOT/'totals.json').read_text(encoding='utf-8'))
    assert data['complete'] and data['test_counts']==[8,8,5,4,3,3] and data['resamples']==20000
    domains=data['domains']
    assert domains==['ISBI','ISBI_1.5','I2CVB','UCL','BIDMC','HK']
    arms=data['arms']
    assert set(arms)==set(ARMS)
    active=arms['B']
    summary=[];seeds=[];stages=[];diffs=[]
    table=[]
    for key in ARMS:
        group=arms[key]
        assert [q['seed'] for q in group]==SEEDS
        for r in group:
            i=r['seed'];mat=r['matrix'];s=r['metrics']
            assert [len(row) for row in mat]==list(range(1,7))
            assert all(0<=v<=100 for row in mat for v in row)
            diag=[row[j] for j,row in enumerate(mat)]
            check(mean(mat[-1]),s['A-Dice']);check(mean(diag),s['initial'])
            check(mean(mat[-1][:5]),s['old_final']);check(mean(diag[:5]),s['old_initial'])
            check(s['old_final']-s['old_initial'],s['BWT'])
            check(100*mean(mat[-1][j]/diag[j]-1 for j in range(5)),s['BWTR'])
            stages.extend([key,i,t,j+1,domains[j],value] for t,row in enumerate(mat,1)
                          for j,value in enumerate(row))
            seeds.append([key,i,*[s[k] for k in KEYS]])
        for k in KEYS:
            v=scores(group,k)
            summary.append([key,int(key=='B'),k,len(v),mean(v),stdev(v)])
        u=data['uncertainty'][key]
        assert len(u['per_seed'])==5
        v=scores(active,'A-Dice')
        if key!='B':v=[a-b for a,b in zip(v,scores(group,'A-Dice'))]
        for a,b in zip(v,u['per_seed']):check(a,b)
        if key!='B':
            diffs.append([key,*v,mean(v),stdev(v),*u['interval']])
            table.append([ARMS[key],avg(scores(group,'A-Dice')),avg(scores(group,'BWT')),
                          f'{mean(v):+.2f}',bounds(u['interval'])])
    write('summary',['arm','known_domain','metric','n','mean','sample_sd'],summary)
    write('seeds',['arm','seed',*KEYS],seeds)
    write('seen',['arm','seed','stage','domain_index','domain','dice_pct'],stages)
    write('contrasts',['reference','s1','s2','s3','s4','s5','delta','sd','p025','p975'],diffs)
    train=data['training']
    assert [(r['seed'],r['stage'])for r in train]==[(i,t)for i in SEEDS for t in range(1,7)]
    for r in train:
        t=r['stage']
        assert r['name']==domains[t-1] and 1<=r['selected_epoch']<=50
        assert r['steps']==50*math.ceil(r['train_slices']/8)
        assert r['total_params']==91081264+(t-1)*4220640 and r['active_params']==91081264
        assert r['adapter_params']==294912 and r['trainable_params']==4220640
        assert abs(r['validated']-r['val'])<=.00001
    assert sum(r['steps']for r in train)==71250
    cols=['seed','stage','name','train_slices','val_slices','steps','selected_epoch','val','validated',
          'total_params','active_params','trainable_params','adapter_params','peak_mib','elapsed_seconds']
    write('training',cols,[[r[k]for k in cols]for r in train])
    checks=data['checks']
    assert [(r['seed'],r['stage'],r['domain']) for r in checks]==[(i,t,j)for i in SEEDS for t in range(2,7) for j in range(1,t)]
    n=sum(r['volumes'] for r in checks)
    pixels=sum(r['pixels']for r in checks)
    changed=sum(r['changed_pixels'] for r in checks)
    maxgap=max(r['max_gap_pp'] for r in checks)
    assert n==490 and pixels==data['repeat_pixels']==1013186560 and changed==data['changed_pixels']
    assert maxgap==data['max_case_gap_pp']
    for r in checks:
        assert r['volumes']==data['test_counts'][r['domain']-1]
        assert 0<=r['changed_pixels']<=r['pixels']
        mat=active[r['seed']-1]['matrix'];j=r['domain']-1
        assert abs(mat[r['stage']-1][j]-mat[j][j])<=r['max_gap_pp']+1.e-7
    cols=['seed','stage','domain','volumes','pixels','changed_pixels','max_gap_pp']
    write('invariance',cols,[[r[k]for k in cols]for r in checks])
    starts=data['anchor_diagnostics']
    assert [r['seed']for r in starts]==SEEDS
    for i,r in enumerate(starts):
        check(r['first_domain_gap'],active[i]['matrix'][0][0]-arms['D3'][i]['matrix'][0][0])
    cols=['seed','first_loss_gap','epoch_one_loss_gap','first_domain_gap']
    write('first_domain',cols,[[r[k] for k in cols]for r in starts])
    bydomain=[]
    for j,name in enumerate(domains):
        init=[z['matrix'][j][j]for z in active]
        last=[z['matrix'][5][j]for z in active]
        initiald6=[z['matrix'][j][j]for z in arms['D6']]
        lastd6=[z['matrix'][5][j] for z in arms['D6']]
        bydomain.append([name,data['test_counts'][j],avg(init),avg(last),
                         f'{mean(last)-mean(init):+.2f}',f'{mean(init)-mean(initiald6):+.2f}',f'{mean(last)-mean(lastd6):+.2f}'])
    delta=mean(scores(active,'A-Dice'))-mean(scores(arms['D6'],'A-Dice'))
    if not changed and maxgap==0:
        conclusion='所有复测掩膜保持一致。该结果依赖真实域编号和冻结的域专属分支，不能推断在未知域编号下也能做到零遗忘。'
    else:
        conclusion='观察到复测差异，不能认定严格保持旧域输出。请结合逐阶段核查表检查这些差异。'
    chunks=['# SAM + LoRA 参数隔离的六域测试结果',
       f"**已知域编号的方案 B** 在六域的最终前景 A-Dice 为 **{avg(scores(active,'A-Dice'))}%**，"
       f"BWT 为 **{avg(scores(active,'BWT'))} 个百分点**。相对于不提供域编号的累积扩展组，最终 A-Dice 相差 {delta:+.2f} 个百分点。",
       '[训练协议](协议.md) · [复现说明](README.md) · [五次结果](tables/seeds.csv) · [阶段矩阵](tables/seen.csv) · [掩膜核对](tables/invariance.csv)',
       '## 旧域的预测是否保持不变',
       f"五个种子各训练六个分支。训练结束后按阶段重建当时已保存的分支集合，用真实域编号选择唯一的 LoRA 和 mask decoder。共执行 105 次域级测试，包含 30 次初测和 75 次旧域复测。后者合计 {n} 次病例级复测，重复计入不同种子和阶段，同一批测试患者共 31 人。",
       f"逐像素比较每次复测与该域初测的二值掩膜，{pixels:,} 个比较位置中有 **{changed:,}** 个变化，最大病例 Dice 差为 {maxgap:.7g} 个百分点。{conclusion}",
       tab(['种子','最终 A-Dice','BWT','BWTR','前五域初学','前五域最终'],
           [[z['seed'],*[f"{z['metrics'][k]:.2f}"for k in ('A-Dice','BWT','BWTR','old_initial','old_final')]]for z in active]+
           [['均值 ± SD',*[avg(scores(active,k))for k in ('A-Dice','BWT','BWTR','old_initial','old_final')]]]),
       '初学分数取该域首次完成训练时的权重。BWT 对前五域的末阶段减初学分数取均值，单位为百分点。BWTR 对相同五域按初学分数归一化后取均值，单位为 %。所有指标都从实际测试矩阵计算。',
       '## 每个域的表现',
       tab(['测试域','例数','初学 Dice','末阶段 Dice','末阶段减初学','相对累积扩展的初学差','相对累积扩展的末阶段差'],bydomain),
       f"方案 B 六域初学 Dice 平均为 {mean(scores(active,'initial')):.2f}%，累积扩展为 {mean(scores(arms['D6'],'initial')):.2f}%。"
       "差距在初学时已经出现。UCL 和 BIDMC 的独立分支初学均值较低，后续保持不变。I2CVB 的独立分支初学时落后，但在末阶段高于累积扩展组。零遗忘说明各域初学后的输出得到保留，不能保证最终分数更高。",
       f"各域先逐例计算体积前景 Dice，再对病例等权平均。最终 A-Dice 对六域等权。报告五个训练种子的平均值和样本标准差。A-Dice 的 95% 重采样区间为 {bounds(data['uncertainty']['B']['interval'])}%。",
       '## 与不使用域编号的历史结果对照',
       '下表列出同一数据划分上的历史组。方案 B 使用真实域编号，每个域单独学习，测试时只选该域的分支。表中差值为方案 B 减去对应历史组的最终 A-Dice，单位为百分点。训练与推理条件同时变化，这些差值不能用于归因或同条件排名。',
       tab(['历史组','A-Dice','BWT','差值','差值的 95% 区间'],table),
       '重采样使用 20261215 为随机种子，20,000 次分别重采样种子和各域病例，各组共享抽样索引。区间为 2.5% 和 97.5% 分位数。结果描述当前六域和有限测试病例的敏感性。独立分支对未见域没有预定路由，因此不计算未来域迁移指标。',
       '## 训练与资源核对',
       f"全部 30 个分支从同一份预训练模型独立初始化，每个种子内使用相同的初始 LoRA 参数值。共 1,500 轮、71,250 次更新。只有验证集用于选轮次。五次首域首批损失与共享 LoRA 历史组的最大差为 {max(z['first_loss_gap']for z in starts):.7g}，首轮累计损失最大差为 {max(z['epoch_one_loss_gap']for z in starts):.5f}。首域也重新训练，两组未共享选中权重。",
       '共享冻结参数 86,860,624 个。每域专属参数 4,220,640 个，其中 LoRA 294,912 个、分割头 3,925,728 个。存储六个分支后每个种子共 112,184,464 个模型参数，相比一个分支增加 23.17%。每次推理只激活一个分支，连同基座共 91,081,264 个参数。']
    (ROOT/'结果.md').write_text('\n\n'.join(chunks)+'\n',encoding='utf-8')
    print('Checked 30 trained branches, 105 seen-domain evaluations and 75 mask comparisons.')
if __name__=='__main__':
    main()
