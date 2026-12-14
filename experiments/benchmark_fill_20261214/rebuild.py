"""Recreate the two experiment tables from subject-free aggregate data."""
import json, csv, math
from statistics import mean, stdev
from pathlib import Path
BASE=Path.cwd()
TABLES=BASE/'tables'
TABLES.mkdir(exist_ok=True)
NAMES={'D3':'LoRA','D4':'LoRA + ER','D5':'LoRA + EWC','D6':'LoRA + 累积扩展'}
DOM=['A-Dice','BWT','BWTR','initial_learning','future','E-FWT']
CLS=['A-Dice','BWT','BWTR','RMA','WCD','foreground','old5','new2']
STRUCT=['MYO','LA','LV','RA','RV','AO','PA']
SEEDS=[1,2,3,4,5]

def read(name):
    return json.loads((BASE/name).read_text(encoding='utf-8'))

def check(x,y):
    assert math.isclose(x,y,abs_tol=1.e-7,rel_tol=0),(x,y)

def csvout(file,columns,body):
    with (TABLES/file).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(columns)
        for row in body:
            assert len(row)==len(columns)
            writer.writerow([round(a,9) if isinstance(a,float) else a for a in row])

def matrix(header,rows):
    lines=['| '+' | '.join(header)+' |','|:---|'+'---:|'*(len(header)-1)]
    for row in rows:
        assert len(row)==len(header)
        lines.append('| '+' | '.join(str(s) for s in row)+' |')
    return '\n'.join(lines)

def vals(rows,k):
    return [r['metrics'][k] for r in rows]

def score(series,digits=2):
    return f'{mean(series):.{digits}f} ± {stdev(series):.{digits}f}'

def fmt(a,signed=False):
    return ' 至 '.join(f'{q:+.2f}' if signed else f'{q:.2f}' for q in a)

def domain(d):
    assert d['complete'] and d['test_counts']==[8,8,5,4,3,3]
    assert d['domains']==['ISBI','ISBI_1.5','I2CVB','UCL','BIDMC','HK']
    assert len(d['training'])==30 and d['max_anchor_difference']<.01
    a=d['arms']
    assert list(a)==list(NAMES)
    csvdata=[];pairs=[];steps=[]
    for label,rows in a.items():
        assert [r['seed'] for r in rows]==SEEDS
        for r in rows:
            m=r['matrix'];s=r['metrics']
            assert len(m)==7 and all(len(row)==6 and all(0<=q<=100 for q in row) for row in m)
            learned=[m[j+1][j] for j in range(6)]
            check(s['A-Dice'],mean(m[-1]));check(s['initial_learning'],mean(learned))
            check(s['BWT'],mean(m[-1][j]-learned[j] for j in range(5)))
            check(s['BWTR'],100*mean(m[-1][j]/learned[j]-1 for j in range(5)))
            check(s['future'],mean(m[i][j]for i in range(1,6) for j in range(i,6)))
            check(s['E-FWT'],mean(m[i][j]-m[0][j]for i in range(1,6) for j in range(i,6)))
            csvdata.append([label,r['seed']]+[s[k]for k in DOM])
            steps.extend([label,r['seed'],i,*row] for i,row in enumerate(m))
        for k in DOM:
            if label=='D6':continue
            diff=[b-c for b,c in zip(vals(a['D6'],k),vals(rows,k))]
            if k=='A-Dice':
                for x,y in zip(diff,d['uncertainty'][label]['per_seed']):check(x,y)
            lo,hi=d['uncertainty'][label]['interval'] if k=='A-Dice' else ('','')
            pairs.append([label,k,*diff,mean(diff),stdev(diff),sum(q>0 for q in diff),
                          sum(q==0 for q in diff),sum(q<0 for q in diff),lo,hi])
    train=d['training']
    for r in train:
        assert r['name']==d['domains'][r['stage']-1] and 1<=r['selected_epoch']<=50
        assert r['steps']==50*math.ceil(r['train_slices']/8)
        assert r['total_params']==91081264+(r['stage']-1)*294912
        assert r['trainable_params']==4220640
    csvout('domain_seeds.csv',['arm','seed',*DOM],csvdata)
    csvout('domain_stages.csv',['arm','seed','stage',*d['domains']],steps)
    csvout('domain_paired.csv',['reference','metric','s1','s2','s3','s4','s5','delta','sd','wins','ties','losses','p025','p975'],pairs)
    ck=['seed','stage','name','steps','selected_epoch','val','train_slices','total_params','trainable_params']
    csvout('domain_training.csv',ck,[[r[k]for k in ck]for r in train])
    previous={key:([mean(r['matrix'][j+1][j]for j in range(5))for r in reps],
                   [mean(r['matrix'][-1][j]for j in range(5))for r in reps])
              for key,reps in a.items()}
    for key,(first,last) in previous.items():
        check(mean(last)-mean(first),mean(vals(a[key],'BWT')))
    lines=['## Domain-CL　SAM + LoRA 累积参数扩展',
       '六个域分别有 8、8、5、4、3、3 名测试患者。先按病例计算前景体积 Dice，再在每个域内对病例等权平均，最后对六域等权平均。四组均为无框 SAM，按相同种子共享首域起点。只有最后一组在本轮补训，其余三组复用原测试结果。',
       matrix(['配置','A-Dice','BWT','BWTR','初学 Dice','未来域 Dice','E-FWT'],
              [[NAMES[key],*[score(vals(rows,k)) for k in DOM]] for key,rows in a.items()]),
       '以下差值按扩展组减去同号种子的对照计算。BWT 是前五域的末阶段分数减去各自初学分数，正差值意味着扩展组的 BWT 更高。BWTR 是相对于初学分数的变化百分数。E-FWT 在尚未学习的 15 个阶段与域组合上，以同一初始模型为参照。',
       matrix(['对照','A-Dice 差值','配对重采样 95% 区间','胜 / 平 / 负','BWT 差值'],
            [[NAMES[key], f"{mean(z['per_seed']):+.2f}",fmt(z['interval'],True),
              ' / '.join(map(str,[sum(v>0 for v in z['per_seed']),sum(v==0 for v in z['per_seed']),sum(v<0 for v in z['per_seed'])])),
              f"{mean(vals(a['D6'],'BWT'))-mean(vals(a[key],'BWT')):+.2f}"]
              for key,z in d['uncertainty'].items() if key!='D6']),
       '### 前五个域的绝对分数与遗忘量',
       matrix(['配置','前五域初学均值','前五域末阶段均值','BWT'],
              [[NAMES[key],score(first),score(last),score(vals(a[key],'BWT'))]
               for key,(first,last) in previous.items()]),
       f"相对共享 LoRA，扩展组的前五域初学均值相差 {mean(previous['D6'][0])-mean(previous['D3'][0]):+.2f} 个百分点，"
       f"末阶段相差 {mean(previous['D6'][1])-mean(previous['D3'][1]):+.2f} 个百分点。"
       "扩展组从较低的初学分数起步，下降幅度较小，但旧域最终平均 Dice 仍然较低。六域 A-Dice 的配对差值区间跨过 0，本次没有观察到相对共享 LoRA 的稳定提升。与 ER 对比时，五个种子的最终 A-Dice 均较低。",
       '### 扩展组的逐个种子结果',
       matrix(['Seed','A-Dice','BWT','BWTR','初学 Dice','未来域 Dice','E-FWT'],
              [[r['seed'],*[f"{r['metrics'][m]:.2f}"for m in DOM]] for r in a['D6']]),
       '### 从初学到最后一个域',
       matrix(['测试域','初学 Dice','末阶段 Dice','末阶段减初学','末阶段减共享 LoRA'],
              [[name,score([r['matrix'][j+1][j]for r in a['D6']]),score([r['matrix'][-1][j]for r in a['D6']]),
                f"{mean(r['matrix'][-1][j]-r['matrix'][j+1][j]for r in a['D6']):+.2f}",
                f"{mean(r['matrix'][-1][j]for r in a['D6'])-mean(r['matrix'][-1][j]for r in a['D3']):+.2f}"]
                 for j,name in enumerate(d['domains'])]),
       f"按域内病例与种子重采样，扩展组 A-Dice 的 95% 分位区间为 {fmt(d['uncertainty']['D6']['interval'])}%。"
       "每增加一个域，编码器在 Q 和 V 上累计 294,912 个参数。部署模型从 91,081,264 个参数增至 92,555,824 个，增幅约 1.62%。每个阶段可训练参数保持 4,220,640 个，分割头共享。旧分支参数固定，新分支和分割头仍会改变旧域输出。",
       '五个种子均复用前两域并补齐四域，共 20 个新增训练阶段、1,000 轮。旧实现进入第三域时冻结检查中断。修复仅在冻结前清除遗留梯度。保留原检查，并验证新增分支的初始输出、训练后冻结参数和新增分支的更新。完整阶段矩阵的第 0 行为未训练模型。']
    return lines

def cardiac(c):
    assert c['complete'] and c['shared_tests']==9
    assert c['verification']=={'cells':30,'stages':15,'whole':5}
    assert c['max_replay_difference']<.01 and c['reused_values']==28
    rows=c['replicas']
    assert [r['seed'] for r in rows]==SEEDS
    output=[];stages=[];guards=[]
    for r in rows:
        m=r['matrix'];s=r['metrics'];g=r['guard']
        assert [len(t) for t in m]==[1,2,3] and len(r['structures'])==7
        assert all(math.isfinite(s[k])for k in CLS) and s['RMA']>0
        assert all(0<=q<=100 for row in m for q in row)
        check(mean(m[-1]),s['A-Dice'])
        check(mean(m[-1][j]-m[j][j] for j in (0,1)),s['BWT'])
        check(100*mean(m[-1][j]/m[j][j]-1 for j in (0,1)),s['BWTR'])
        check(mean(r['structures']),s['foreground'])
        check(mean(r['structures'][:5]),s['old5'])
        check(mean(r['structures'][5:]),s['new2'])
        assert g['steps']==56400 and 0<=g['clipped']<=g['steps']
        output.append([r['seed'],*[s[k]for k in CLS],*r['structures']])
        stages.extend([r['seed'],t+1,j+1,z] for t,row in enumerate(m)for j,z in enumerate(row))
        guards.append([r['seed'],g['steps'],g['clipped'],g['peak_preclip_norm']])
    csvout('class_seeds.csv',['seed',*CLS,*STRUCT],output)
    csvout('class_stages.csv',['seed','stage','task','local_dice'],stages)
    csvout('class_clipping.csv',['seed','incremental_updates','clipped_updates','peak_preclip_norm'],guards)
    clipped=sum(r['guard']['clipped'] for r in rows)
    updates=sum(r['guard']['steps'] for r in rows)
    ranks=[['均值 ± SD',*[score(vals(rows,m),4 if m=='RMA' else 2) for m in CLS]]]
    return ['## Class-CL　LGKD',
       '项目采用 2D ResUNet32 的 LGKD 适配。基础阶段不裁剪，两个增量阶段使用 1.0 的总梯度范数上限。seed 1 从原基础任务权重重训后两段，seed 2 复用前两段并从第三段开头重训。seed 3–5 使用已有同配置权重。每个种子的两个增量阶段合计 56,400 步更新。五份模型的三个阶段均用相同的真实测试集重新评分。',
       matrix(['Seed','A-Dice','BWT','BWTR','RMA','WCD','七类前景','前五类','后两类'],
              [[r['seed'],*[format(r['metrics'][k],'.4f' if k=='RMA' else '.2f')for k in CLS]]for r in rows]+ranks),
       '局部 A-Dice 保留历史评估的任务条件，三个任务各 900 张切片，按患者体积先平均类别（含背景）再平均患者和任务。绝对 BWT 和相对 BWTR 在前两个任务上计算。RMA 使用之前的同种子独立任务测试参照，平均第二、三任务初学分数与对应参照的比值。',
       '整心文件共 1,350 张切片，和三个局部任务共用 9 名测试患者。WCD 逐切片平均八类且包含背景和空类匹配。七类前景采用全通道竞争，按结构和病例等权计算体积 Dice，排除背景。前五类为心肌、左心房、左心室、右心房和右心室，后两类为主动脉和肺动脉。',
       matrix(['指标','五次均值 ± SD','重采样 95% 区间'],
              [[title,score(vals(rows,key)),fmt(c['intervals'][key])]for key,title in [('A-Dice','局部 A-Dice'),('foreground','七类前景 Dice')]]),
       matrix(['结构',*STRUCT],[['体积 Dice',*[score([r['structures'][i]for r in rows])for i in range(7)]]]),
       f"五个种子的 {updates:,} 步增量更新中，{clipped:,} 步（{100*clipped/updates:.2f}%）触发梯度裁剪。裁剪几乎贯穿增量训练，报告该结果时应注明上限 1.0。这一版本和早期四次混合配置的差异不能单独归因于裁剪。",
       f"复用权重对应的 28 个分数与原测试程序的最大差值为 {c['max_replay_difference']:.6g} 个百分点。早期未裁剪的 seed 1、原有非有限训练及 seed 2 历史超时记录均保留，未混入这组五次统计。此次补训从已保存的阶段边界重启，原检查点未包含完整随机状态，不能据此认定后续轨迹与历史中断前逐步相同。"]

def run():
    d=read('domain.json');c=read('class.json')
    dm=domain(d);cm=cardiac(c)
    summary=[]
    for name,arm,rows,cols in [('Domain-CL',k,r,DOM)for k,r in d['arms'].items()]+[('Class-CL','LGKD',c['replicas'],CLS)]:
        for metric in cols:
            y=vals(rows,metric)
            summary.append([name,arm,metric,len(y),mean(y),stdev(y)])
    csvout('summary.csv',['scenario','arm','metric','n','mean','sample_sd'],summary)
    header=['# 六域参数扩展与心脏 LGKD 补跑结果',
         f"**SAM + LoRA 累积扩展**在六域测试上的最终前景 A-Dice 为 **{score(vals(d['arms']['D6'],'A-Dice'))}%**。"
         f"**LGKD** 在心脏测试集的局部 A-Dice 为 **{score(vals(c['replicas'],'A-Dice'))}%**。"
         "两组的任务、标签和评分方式不同，各自在相应的协议内解释。",
         '[实验协议](协议.md) · [复算说明](README.md) · [指标汇总](tables/summary.csv) · [六域逐次](tables/domain_seeds.csv) · [六域差值](tables/domain_paired.csv) · [心脏逐次](tables/class_seeds.csv)',
         '所有均值 ± 样本标准差均来自五个训练种子。Dice 和 BWTR 按百分制列示，绝对转移量和组间差值用百分点，RMA 为比值。以 20261214 为随机种子，分别对训练种子和病例进行 20,000 次交叉重采样。域内病例按原样本量抽取，对照使用相同索引，心脏各任务共享同一组受试者索引。报告 2.5% 和 97.5% 分位点，仅描述当前有限样本的敏感性。']
    (BASE/'结果.md').write_text('\n\n'.join(header+dm+cm)+'\n',encoding='utf-8')
    print('Rebuilt four domain rows and five protected class replicas.')

if __name__=='__main__':run()
