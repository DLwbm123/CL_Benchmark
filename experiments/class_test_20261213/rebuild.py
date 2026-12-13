"""Reconstruct the public test-only summaries from deidentified per-seed metrics."""
from pathlib import Path as P
import json, sys, statistics as st
root=P(__file__).resolve().parent
sys.path.insert(0,str(root/'src'))
from analyse import *
from mapping import SHORT,PAPER,NATIVE,EXTRAS
def pretty(q,key,digits=2):
    z=q.get(key)
    if not z:return '—'
    mu=f"{z['mean']:.{digits}f}"
    sd=z.get('sd')
    if sd is not None:mu+=f' ± {sd:.{digits}f}'
    return mu.replace('-','−')
def aggtable(lines,keys,ss,method='方法'):
    lines.extend(['| '+method+' | 有效末轮数 | A-Dice | BWTR | RMA | WCD | 七类前景 |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for g in keys:
        z=ss[g]
        n=z.get('A-Dice',{}).get('n',0)
        lines.append('| '+' | '.join([SHORT[g],str(n),*[pretty(z,k,4 if k=='RMA' else 2) for k in (*METRICS,'foreground')]])+' |')
    lines.append('')
def report():
    groups,vals,s=rebuild(root)
    meta=as_json(root/'verification.json')
    assert meta['records']==sum(len(v) for v in groups.values())
    main=[g for g in PAPER if all(s[g].get(k,{}).get('complete') for k in METRICS)]
    main.sort(key=lambda g:-s[g]['A-Dice']['mean'])
    lines=['# Class-CL 归档权重的固定测试集复测','',
           '2026-12-13。本表只包含归档权重推理。三个局部任务和整心测试均为同一批 9 例保留患者。局部任务各 900 张，整心共 1,350 张。表格只报告固定测试划分上的结果。','',
           '各表按实际有效次数汇总，默认均值 ± 样本标准差。RMA 为比值，其他分数采用百分制。A-Dice 是三个局部任务的末轮均值，BWTR 是相对遗忘量。WCD 按切片计算，含背景及空类匹配。七类前景按完整体积计算，等权平均患者和前景结构。不同指标不能互换。','',
           '## 1　原始可用的五次结果','',
           '按 A-Dice 均值排序。每行固定读取来自 5 个训练编号的各阶段权重。回放方法有完整无偏损失目录时固定使用该版本。常规配置单列。仅按相同监督条件和相同覆盖范围比较。','']
    aggtable(lines,main,s)
    q=meta['ranking']
    assert q['top']==main[:2]
    low,high=q['crossed']['gap_interval']
    lines.extend([f"按 A-Dice 均值，{SHORT[main[0]]} 与 {SHORT[main[1]]} 相差 {q['gap']:.2f} 个百分点，前者在 {q['seed_wins']}/5 个种子中领先。以训练编号和患者为两个配对维度同时有放回重采样 20,000 次，差值的 95% 百分位区间为 [{low:.2f}, {high:.2f}]。相同患者的三个局部任务始终一起抽取。该统计表示本批数据的敏感性。",'',
                  '### 原始故障、修复版和部分标注联合训练','',
                  '原始 LwF 的非有限权重不计分，只有最后一个 seed 保留完整结果。修复版使用此前已完成的数值修复续训序列。部分标注联合训练与每例同时拥有七类标注的全监督上界分开。三者均不进入上述主排名。',''])
    aggtable(lines,['lwf','lwf_repaired','joint'],s)
    if 'controller_WCD' in s['dan']:
        lines.extend(['DAN 整心入口按归档实现调用同一控制器。分别使用与每个输出头对应的控制器时，诊断 WCD 为 '+pretty(s['dan'],'controller_WCD')+'，七类前景为 '+pretty(s['dan'],'controller_fg')+'。未利用测试分数选择实现。PNN 的批量背景通道保留单图语义，并已与原单图输出核对。',''])
    lines.extend(['## 2　其他保留的 Class-CL 方法','',
                  '下列方法沿用各自归档中的训练配置，独立读取其分阶段权重。即便网络与训练预算相近，也不把该组混入上面的固定比较。早期训练中 LGKD 第 2 个编号未保存末轮，因此该行不是五次结果。',''])
    aggtable(lines,['extra_'+k for k in EXTRAS],s)
    lines+=['## 3　其他归档配置与独立参照','',
            '无偏损失版本与常规训练分别列出。独立单任务参照只使用其对角项计算 RMA，不参与方法排名。下表未将相同方法的两个配置合并。','']
    aggtable(lines,[g for g in SHORT if track(g)=='alternative'],s,'独立配置')
    lines.extend(['以下单份目录没有 5 个可确认的种子编号，不推断它们能代表五次实验。缺值表示没有可用分数。',''])
    aggtable(lines,[g for g in SHORT if track(g)=='unnumbered'],s,'未编号目录')
    lines.extend(['## 4　独立的整心前景评测','',
                  '表中各组使用全心脏测试文件和各自原始输入流程。先在完整病例上计算前景 Dice，再平均七类。旧类 BWT 为前五类相对初学时的平均变化，单位为百分点。患者流对照共享第一阶段权重，同一配对使用两次首阶段评分的均值。','',
                  '| 设置 | 次数 | 七类前景 Dice | 旧五类 | 新两类 | 旧类 BWT |','|---|---:|---:|---:|---:|---:|'])
    for n in NATIVE:
        g='native_'+n
        lines.append('| '+' | '.join([SHORT[g],str(s[g]['foreground']['n']),*[pretty(s[g],k) for k in ['foreground','old','new','old_BWT']]])+' |')
    counts=meta['scores']
    lines.extend(['', '## 5　复核与数据边界','',
                  f"检查 {meta['records']} 条配置及种子记录，覆盖 {counts['stages']} 个有效局部评测阶段、{counts['cells']} 个已见任务单元、{counts['whole']} 个末轮整心读出和 {counts['native']} 个独立前景评测阶段。错误和缺失保留在[核查记录](verification.json)中。上述数字包括对照、参照和未编号目录，不能当成独立方法数。",'',
                  '每项已见任务得分均用保留在受控环境中的病例级交并计数复核，切片 WCD 由逐类别的切片得分和复核。不同模型间检查对应测试病例的真值计数和顺序。该检查不代替患者身份核验。固定权重复测不改训练、不按测试成绩筛选模型。后续 GPM 配对重训与这部分分开报告。','',
                  '[五次汇总](tables/test_summary.csv) · [逐次成绩](tables/test_seeds.csv) · [三阶段矩阵](tables/stages.csv) · [按指标排名](tables/test_ranks.csv) · [覆盖与失败](tables/coverage.csv) · [补充复测差异](tables/supplement_audit.csv) · [复算说明](README.md)'])
    import csv
    notes=list(csv.DictReader((root/'tables/supplement_audit.csv').read_text().splitlines()))
    peaks=[]
    for key in ('max_local_gap_pp','WCD_shift_pp','max_native_class_gap_pp'):
        peaks.append(max(abs(float(z[key])) for z in notes if z[key]))
    lines+=['',f"补充方法 44 条完整记录的局部单元与历史测试日志最大绝对差为 {peaks[0]:.4f} 个百分点，WCD 最大绝对差为 {peaks[1]:.4f} 个百分点。另 35 条 MedSAM 和病例流记录逐类比较，最大绝对差为 {peaks[2]:.4f} 个百分点。这些是已有测试结果的复核，不代表独立的新病例。"]
    if (root/'inventory.json').is_file():
        lines+=['','[GPM 与其他方法异常核查](GPM异常核查.md)　·　[原清单外的 22 组归档](tables/other_archives.csv)　·　[补充方法分类头](tables/classifier_checks.csv)']
    if (root/'pairs.json').is_file():
        lines+=['','[GPM 五组配对重训](GPM配对重训.md)　·　[增补协议](增补协议.md)']
    (root/'测试集结果.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':report()
