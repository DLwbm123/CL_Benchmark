"""Chinese decision report built from numerical summaries only."""
from tables import data, exists, Path
from resample import np, itertools
from statistics import mean
lines=[]
def put(s=''):lines.append(s)
def table(cols,rows):
    put('| '+' | '.join(cols)+' |')
    put('|'+'|'.join(['---']+['---:']*(len(cols)-1))+'|')
    for row in rows:
        assert len(row)==len(cols)
        put('| '+' | '.join(map(str,row))+' |')
    put()
def pm(q):return f"{q['mean']:.2f} ± {q['sd']:.2f}"
def interval(q,k='crossed_95',d=2):
    if k not in q:return '—'
    x,y=q[k]
    return f'[{x:.{d}f}, {y:.{d}f}]'
def pct(x):return f'{100*x:.1f}%'
def wins(q):return '/'.join(str(q[k]) for k in ['positive','equal','negative'])
def diff(q):return f"{q['mean']:+.2f} {interval(q)}"
def rank(v):return ' ＞ '.join(method[m] for m in v['order'])
method={'sgd':'SGD','ewc':'EWC','er':'ER','ted':'TED','cauaug':'CauAug'}
order={'default':'123456','reverse':'654321','alternate':'356412'}
def start():
    put('# Benchmark 四项补实验结果\n')
    put('本次限定在异常排查、医学专用方法正式测试、任务顺序鲁棒性、统计可靠性与排名稳定性。各轨道的模型、训练预算、标签和评分方式分别锁定。下文只在可比组内做配对。独立的核验结果保留原始异常与修复后记录，未改论文或历史结果。\n')
    put('## 主要发现\n')
    q=data('medical')['channels']['micro']
    ma=q['A']['pairs']['cauaug-ted'];mb=q['BWT']['pairs']['cauaug-ted']
    put(f"- **医学方法**　CauAug 相对 TED 的最终前景 Dice 差为 {diff(ma)} 个百分点。CauAug 在旧域的 BWT 高 {mb['mean']:.2f} 点，但在刚学完各域时低 1.72 点。")
    if exists('ordering'):
        z=data('ordering')
        r=z['channels']['legacy']['overall']['matched']['A']
        zz=data('stability')['ordering']['legacy']['A']
        base=z['channels']['legacy']['overall']['matched']['A']
        put(f"- **顺序**　两条同实现新顺序的平均 A-Dice 均为 ER 第一、SGD 第二、online EWC 第三。按 seed 先平均两序后，ER 对 SGD 的配对差为 {diff(base['pairs']['er-sgd'])} 点。EWC 对 SGD 为 {diff(base['pairs']['ewc-sgd'])} 点。")
    if exists('repaired'):
        r=data('repaired')
        put(f"- **异常**　LwF 的 Class 与 Organ 各 5 个 seed 完成修复性续训，病例前景 Dice 分别为 {pm(r['heart']['foreground'])} 和 {pm(r['organ']['case']['A'])}。原先无效的权重仍标为失败或缺失。")
    if exists('splits'):
        counts=[t for y in data('splits')['checks'].values() if 'check' in y for t in y['check']['match']]
        put(f"- **Class 数据来源**　核验的 35 条局部标签历史序列有 {counts.count('val')} 条只与 2 例验证集相符。针对性复测另存了 9 例测试集结果。历史局部矩阵不能直接当作这 9 例的测试表现。")
    put('- **排名**　旧六域 SGD 和 online EWC 的 RMA 均值只差 0.00023。逐一去掉可用的 5 个任务项，3 次改变完整排序。单个均值不足以区分这对方法。\n')
    put('Dice 用百分制，差值和绝对迁移量用百分点，BWTR 是相对变化百分数，RMA 是无量纲比值。± 表示 5 个 seed 的样本标准差。若无单独说明，方括号为 20,000 次 seed 与域内病例配对交叉重采样的 95% 百分位区间。胜/平/负按左侧差值的正、零、负统计。\n')
def medical():
    d=data('medical');stats=d['channels']['micro'];case=d['channels']['case']
    put('## 1　医学专用方法正式测试\n')
    put('TED、CauAug 均沿用原作者 U-Net 的项目适配版，每域 50 轮，seed 为 41、43、47、53、59。从原先的验证选择锁定全部 60 个阶段模型。先复现 210 个阶段与已见域组合的保留验证分数，最大绝对差为 0。随后测试原划分 31 例，同样得到 210 个组合。两个方法末阶段均未出现整例前景零交集。切片归一化、单切片批统计及各方法的输入处理见[协议](协议.md)。\n')
    put('主分数先在每域累计前景交集与两侧体素数，再对六域等权。旧域指前五域。初学均值取各域刚学完时的分数。BWT 以旧域自己的初学表现为基线，峰值差用末阶段减去先前最好值。\n')
    rows=[]
    for label,key in [('初学均值','initial_skill'),('末轮旧域','old'),('末轮六域 A-Dice','A'),('绝对 BWT','BWT'),('相对 BWTR','BWTR'),('末轮减先前峰值','final_minus_prepeak'),('病例等权 A-Dice','case')]:
        v=case['A'] if key=='case' else stats[key]
        g=v['pairs']['cauaug-ted']
        rows.append([label,pm(v['arms']['ted']),pm(v['arms']['cauaug']),diff(g),wins(g)])
    table(['指标','TED','CauAug','CauAug − TED 与 95% 区间','胜/平/负'],rows)
    z=stats['A'];g=z['pairs']['cauaug-ted'];r=z['ranking']
    put(f"病例固定仅抽 seed 的区间为 {interval(g,'seed_95')}，seed 固定仅抽病例为 {interval(g,'patient_95')}。逐一去掉一个域后，差值范围为 {interval(g,'omit_one_range')}。CauAug 在交叉抽样中排第一的频率为 {pct(r['cross_winner_share']['cauaug'])}，原始 seed 中有 {g['negative']} 次反向。这一频率描述这批数据的敏感性。\n")
    put('![旧域保持和测试差异](figures/medical.png)\n')
def anomaly():
    f=data('integrity');d=data('anomaly')
    put('## 2　异常诊断与受限修复\n')
    put(f"预选 {f['sequences']} 条历史序列，共 {f['expected_slots']} 个应有阶段文件。{f['passed']} 个载入后权重及缓冲均有限，{f['invalid']} 个含非有限数，{f['missing']} 个缺失。后两类均为 LwF。历史测试日志里即使留有分数，也不能替代这些失败记录。\n")
    put('### 2.1　LwF 数值诊断\n')
    put('Class 的 seed 1–4 在任务 2 的首个 epoch 就记录 NaN，任务 2、3 的权重均非有限。只有 seed 5 的原末轮权重有效。Organ 的 seed 2 在任务 3 起失效，其余四个 seed 缺任务 4 权重。其中 seed 1 在中断前也出现 NaN，另外三个没有观察到同类记录。\n')
    put('原蒸馏用 softmax 后取幂、归一化并取对数。相同温度下直接使用 softmax(z/2) 和 log_softmax(z/2)，普通样例的损失差和梯度最大差分别为 5.96×10⁻⁸ 和 2.24×10⁻⁸，极端样例仅原式非有限。这个例子支持下溢机制，不能证明每次历史中断都由此导致。\n')
    if exists('repaired'):
        a=data('repaired');h=a['heart'];o=a['organ']
        put('复用每组全部 5 个有限的第一阶段权重。余下 25 个阶段每阶段仅预热当前输出头 50 轮，再训练 150 轮。温度 2、蒸馏系数 3、L2 系数 0.0005 均保留。新执行器同时改变了计算精度和随机流，修复结果单列，不估算相对无效基线的收益。\n')
        selected=[('Class，切片 WCD',h['legacy']),('Class，七类病例前景',h['foreground']),('Class，前五类',h['old5']),('Class，后两类',h['new2']),('Organ，含背景 A-Dice',o['legacy']['A']),('Organ，病例前景 A-Dice',o['case']['A']),('Organ，病例前景 BWT',o['case']['BWT'])]
        table(['修复后指标','5 seed 均值 ± SD','交叉 95% 区间'],[[n,pm(q),interval(q)] for n,q in selected])
        if exists('class_readout'):
            local=data('stability')['class_local']
            gap=data('class_readout')['reference_gap_pp']
            put(f"**Class 局部标签口径**　按项目入口，先取当前标签范围，先前类别映射为背景。用唯一有效的原末轮 seed 5 对 6 个单元复核，验证集最大偏差 {gap:.4f} 点，测试集偏差达 9.24 点。修复后的 30 个单元统一读取 9 例测试集。此表只重采样 seed，三个任务的 9 例记录未作为 27 个独立样本。\n")
            table(['任务内指标','均值 ± SD','仅 seed 的 95% 区间'],[[metric,pm(local[k]),interval(local[k],'seed_95')] for metric,k in [('A-Dice','A'),('BWT','BWT'),('BWTR','BWTR')]])
        put('Organ 用已知任务号，四组测试集分别有 10、4、7、30 例。Class 用整心 9 例，1,350 张切片，7 个前景结构。切片 WCD 只保留 seed 离散度。未将切片视为独立受试者。\n')
        ratio=o['case']['BWTR']
        if ratio.get('omitted_intervals'):
            put(f"Organ 前景 BWTR 在原始 5 个 seed 均有定义。20,000 次抽样中，仅抽病例有 {ratio['undefined_patient_draws']:,} 次、交叉抽样有 {ratio['undefined_crossed_draws']:,} 次至少一个入选 seed 的旧任务初学分数为零，无法计算相对变化。相应区间留空，不给分母加平滑项。绝对 BWT 不受此问题影响。\n")
    if exists('splits'):split_audit()
    put('### 2.3　整心评分和推理路径\n')
    put('WCD 沿用切片内含背景的八类平均，真值与预测同空的类别得满分。全背景预测也得到 57.96，病例前景为 0。病例前景先按完整体积算各结构 Dice，再等权平均结构与病例。以下只用于定位差异。\n')
    rows=[]
    for label,k in [('DAN 当前入口','dan_regular'),('DAN 对应控制器','dan_matched'),('ER 常规','er_regular'),('ER 的 ml- 配置','er_ml'),('SGD','sgd_regular'),('Joint 当前归档','joint_regular'),('MiB','mib_regular')]:
        x=d['per_path'][k]
        rows.append([label]+[pm(x[metric]) for metric in ('legacy','foreground','old5','new2')])
    table(['归档路径','WCD','七类前景','前五类','后两类'],rows)
    a,b=d['dan_matched_minus_original'],d['er_ml_minus_regular']
    put(f"- DAN 的整心分支原先三个头都调用控制器 0。按头调用 0、1、2 并保持通道拼接后，WCD 变化 {a['legacy']['mean']:+.2f} 点，病例前景却变化 {diff(a['foreground'])} 点。原入口重测有 4 个 seed 与同名最新日志相差超过 7 点，不能据此恢复未知的历史版本。")
    put(f"- ER 的 ml- 版本相对普通版本，病例前景差值为 {diff(b['foreground'])} 点。训练时 mib 开关和回放小批量 8 到 1 同时变化，无法将差异单独归因于损失。Joint 归档的部分标注与训练时序也不足以确认全标注上界。\n")
    put('![整心评估诊断](figures/diagnostic.png)\n')
    put('### 2.4　Organ 归档复核\n')
    g=data('replay')
    table(['方法','同名最近完整日志','末轮复测','最大逐 seed 绝对差'],[[m.upper() if m!='joint' else 'Joint',f"{mean(t['latest'] for t in v):.3f}",f"{mean(t['evaluation'] for t in v):.3f}",f"{max(abs(t['delta']) for t in v):.4f}"] for m,v in g.items()])
    put('四种方法分别用已锁定的五个末轮权重，四任务等权计算含背景分数。旧日志中部分方法存在重复测试版本。这里保留每个编号的历史范围和最近完整记录，未按表现挑选。\n')

def split_audit():
    z=data('splits');rows=[]
    put('### 2.2　局部标签的验证集与测试集核验\n')
    put('相同阶段权重、相同前向和局部标签处理，分别读取原验证及测试划分。按 seed 对 3 个阶段的 6 个已见任务单元取最大绝对误差。全部不超过 0.1 点视为该来源在数值上相符。无论是否相符都保留两个来源。第一列分数来自同名最近完整日志。独立参照只在各自初学时具有参照含义。\n')
    names={'sgd':'SGD','er':'ER 常规','er_ml':'ER 的 ml- 配置','mib':'MiB','rma':'独立参照','joint':'Joint','dan':'DAN'}
    for m,label in names.items():
        d=z['checks'][m];c=d['check']['match']
        rows.append([label]+[pm(d[p]['A']) if m!='rma' else '—' for p in ('archived','val','test')]+[c.count('val'),c.count('test'),c.count('both'),c.count('unresolved')])
    table(['路径','日志 A-Dice','验证 A-Dice','测试 A-Dice','仅验证相符','仅测试相符','两者相符','均不相符'],rows)
    alltags=[tag for m in names for tag in z['checks'][m]['check']['match']]
    put(f"35 条归档序列中有 {alltags.count('val')} 条仅与验证集相符，{alltags.count('test')} 条仅与测试集相符，{alltags.count('both')} 条两者均相符，{alltags.count('unresolved')} 条均不相符。另列的原 LwF seed 5 只与验证集相符。这些证据针对本次读取的局部任务矩阵。整心文件、其他场景和未核对版本应分别判断。\n")
    if exists('class_batch1'):
        alt=data('class_batch1')['rows']
        put(f"DAN seed 2 有一个单元与最近归档相差 0.1012 点，保留不相符标记。按原入口的单切片 batch 1 对 5 个种子的 30 个验证单元再核对，{sum(v['matched_cells'] for v in alt)} 个落在既定阈值内，与批处理结果最大绝对差为 {max(v['max_difference_from_batch12'] for v in alt):.5f} 点。\n")
    put('![Class 局部标签的来源核查](figures/class_split.png)\n')
    q=z['rank_test']
    rows=[]
    for m in ('sgd','er','mib'):
        a=q['A']['arms'][m];b=q['RMA']['arms'][m]
        rows.append([names[m],pm(a),interval(a),pm(q['BWT']['arms'][m]),f"{b['mean']:.4f} ± {b['sd']:.4f}",pct(q['A']['ranking']['cross_winner_share'][m])])
    table(['原 RMA 子组','测试 A-Dice','交叉 95% 区间','测试 BWT','同划分 RMA','A-Dice 第一频率'],rows)
    old=data('sensitivity')['rma']['seq-mmwhs_legacy']['standalone']['order']
    put('旧局部矩阵的 RMA 均值排序为 '+' ＞ '.join(names[m] for m in old)+'。重新读出测试划分并使用同划分独立参照后，排序为 '+' ＞ '.join(names[m] for m in q['RMA']['ranking']['order'])+'。\n')
    ev=q['A']['pairs']['er-sgd']
    put(f"原始测试样本下，常规 ER − SGD 的 A-Dice 差为 {diff(ev)} 点。仅抽病例的区间为 {interval(ev,'patient_95')}。加入训练随机性后区间跨过 0，故不能仅凭病例重采样判定两者稳定分出高低。\n")
    put('仅在预先已有完整同组矩阵的 SGD、常规 ER 和 MiB 间核对排名，采用同 seed 独立训练权重在测试划分的初学成绩作 RMA 参照。依据已核实的病例顺序，三个测试任务共享 9 个病例索引。局部标签成绩依赖现有任务号和输出屏蔽，不能代表无任务号的七类整心预测。\n')
def ordering():
    if not exists('ordering'):return
    d=data('ordering');r=d['channels']['legacy'];case=d['channels']['case']
    st=data('stability')['ordering']['legacy']
    labels=st['A']['order_names']
    put('## 3　任务顺序鲁棒性\n')
    put('固定六个前列腺域，1–6 为 BIDMC、HK、ISBI、UCL、ISBI 1.5、I2CVB。每序 SGD、online EWC、ER 各 5 个 seed，共 45 条序列。测试每条的 6 个阶段 × 6 个域，按物理域号对齐，得到 1,620 个分数单元。每次重新训练的常规序列为 42,750 步。首域 EWC 的惩罚尚未生效，复用匹配的 SGD 首域参数，再单独计算 Fisher。\n')
    sel=d['selection']
    if sel['source']=='fresh':
        put('时间门槛通过，默认序也整组重训。三种顺序使用同一执行器、相同 seed 初始参数和按域固定的样本次序。所有新顺序在训练与来源判定结束后统一测试。\n')
    else:
        gap=data('ordering_matrices')['max_archive_delta_pp']
        put(f"按预设规则，30 条序列累计训练 {sel['duration']/3600:.2f} 小时，并行部分也计入。统一重训原序所需余量门槛为 {sel['threshold']/3600:.2f} 小时，判定时余量为 {sel['available']/3600:.2f} 小时。默认序 123456 因此整组复用 15 条旧序列，复测 90 个阶段。540 个单元对原日志的最大偏差为 {gap:.4f} 点。旧执行器与新训练的数值精度和随机流不同。原序仅作参考，不推算零阶段参照。下文只在 654321 和 356412 之间比较顺序变化及排名。\n")
    put('主指标按原协议先在病例内平均背景和前景，再按病例和域等权。前景项去掉背景。BWT 是旧域末轮与初学的平均绝对差。BWTR 先分别除以各域初学分数再平均。\n')
    rows=[]
    for name,q in r['by_order'].items():
        for m in ['sgd','ewc','er']:
            g=[pm(q[k]['arms'][m]) for k in ('A','BWT','BWTR')]
            rows.append([order[name],method[m]]+g+[pm(case['by_order'][name]['A']['arms'][m])])
    table(['顺序','方法','A-Dice','BWT','BWTR','前景 A-Dice'],rows)
    put('![顺序比较](figures/ordering.png)\n')
    put('### 3.1　排名与变化幅度\n')
    rows=[]
    for name in labels:
        a=r['by_order'][name]['A']['ranking'];b=case['by_order'][name]['A']['ranking']
        rows.append([order[name],rank(a),rank(b),pct(a['seed_exact_order']),pct(a['cross_exact_order']),pct(a['omit_one_exact_order'])])
    table(['顺序','含背景均值排序','前景均值排序','单 seed 一致','交叉重采样一致','去掉一域后一致'],rows)
    put('一致率指完整名次与本序全样本均值排序完全相同的比例。去掉一域只改变评估聚合，没有改变训练。以下区分先对 seed 求均值再看顺序极差，以及在每个 seed 内求极差再平均。\n')
    rows=[]
    for m in ['sgd','ewc','er']:
        q=r['overall']['matched']['A']
        z=q['paired_range_over_orders']['arms'][m]
        rows.append([method[m],pm(q['arms'][m]),f"{st['A']['order_ranges'][m]:.2f}",pm(z),pct(q['ranking']['cross_winner_share'][m]),pct(st['A']['averaged']['paired_seed_resample_first'][m])])
    table(['方法','跨顺序平均 ± SD','均值极差','seed 内极差 ± SD','交叉抽样第一','仅抽 seed 第一'],rows)
    put('所有顺序先在同一 seed 内等权，再比较方法。表中区间保留顺序和方法间的配对。没有把 15 条轨迹当作 15 个独立 seed。\n' if len(labels)==3 else '两条新顺序先在同一 seed 内等权，再比较方法。区间保留顺序和方法间的配对。\n')
    rows=[]
    for m,q in r['overall']['matched']['A']['pairs'].items():
        rows.append([m,diff(q),wins(q),diff(case['overall']['matched']['A']['pairs'][m]),diff(r['overall']['matched']['BWT']['pairs'][m])])
    table(['方法差','A-Dice 差与 95% 区间','胜/平/负','前景差与 95% 区间','BWT 差与 95% 区间'],rows)
    rows=[]
    for pair,stats in st['A']['pairs_of_orders'].items():
        right,left=pair.split('-');flipped=[k for k,g in stats['contrasts'].items() if g['flipped']]
        rows.append([order[left]+' → '+order[right],f"{stats['tau_a_of_means']:.2f}",f"{stats['mean_within_seed_tau_a']:.2f}",f"{stats['seed_top_match']}/5",'、'.join(flipped) or '无'])
    table(['顺序对','均值排序 τ-a','seed 内平均 τ-a','第一名相同','均值方向翻转的方法差'],rows)
    left,right=(r['by_order'][name]['A']['pairs']['ewc-sgd'] for name in ('reverse','alternate'))
    change=st['A']['pairs_of_orders']['alternate-reverse']['contrasts']['ewc-sgd']
    put(f"**均值一致仍可能掩盖逐 seed 换序。** 以 A-Dice 的 EWC − SGD 为例，同一 seed 从逆序换到另一顺序后，{change['seeds_flipped']}/5 个配对的符号改变。{sum(min(abs(a),abs(b))<.05 for a,b in zip(left['values'],right['values']))} 个配对至少有一端的差值小于 0.05 点。两个顺序的差值之差为 {change['difference_in_differences']['mean']:+.2f} 点，穷举 seed 区间为 {interval(change,'seed_95')}。不能据此判定有稳定的交互效应。\n")
    table(['EWC − SGD','seed 1','seed 2','seed 3','seed 4','seed 5'],[[name]+[f'{v:+.3f}' for v in ds['values']] for name,ds in [('654321',left),('356412',right)]])
    put('![配对种子和换序](figures/rank_change.png)\n')
    put('τ-a 比较所有方法对的相对次序。1 表示完全一致，−1 表示完全相反。固定的少数顺序只能检验这些具体任务流，不能外推到全部 720 种排列。最后一个域不同也会改变 BWT 纳入的旧域集合及迁移指标的权重。\n')
    ranges=r['overall']['matched']['A']['differences_by_order']
    rows=[[method[m],diff(rows_['alternate-reverse']),wins(rows_['alternate-reverse'])] for m,rows_ in ranges.items()]
    table(['方法','356412 − 654321 的 A-Dice 差','胜/平/负'],rows)
    put('### 3.2　向前迁移的参照与权重\n')
    put('未来域绝对 Dice 为矩阵上三角 15 项的均值。E-FWT 逐项减去本 seed 对相应域的未训练分数，标准 FWT 取每个未来域首次学习前一步的 5 项。等域 E-FWT 先在域内平均再对这 5 个域等权。新执行器实测了所有未训练参照。\n')
    rows=[]
    for name in labels:
        q=r['by_order'][name]
        for m in ['sgd','ewc','er']:
            rows.append([order[name],method[m]]+[pm(q[k]['arms'][m]) for k in ['future_absolute','E_FWT','FWT','equal_domain_E_FWT']])
    table(['顺序','方法','未来域绝对 Dice','E-FWT','标准 FWT','等域 E-FWT'],rows)
    put('两个新顺序中，跨 seed 的 E-FWT 波动远大于未来域绝对 Dice 的波动。ER 在 654321 上的平均 E-FWT 排第三，在 356412 上排第一。最终保留性能的排名不能替代初见未来域时的排名。\n')
def historical():
    d=data('sensitivity')
    put('## 4　统计可靠性与历史排名\n')
    put('以下使用已有完整测试矩阵，分别覆盖 RMA 的 17 组 85 条记录，以及具备组内比较条件的迁移分析 11 组 55 条记录。旧六域适配方法使用 ResUNet，与第 1 节的作者 U-Net 分开。Class 的旧 ER 是普通路径。没有训练额外模型。\n')
    if exists('splits'):
        put('旧 Class 原组的局部矩阵及独立参照存在验证与测试划分问题。此处仅展示其历史统计性质。测试划分的对应核验见 2.2 节。其他旧适配组未在本次逐一核对输入来源。\n')
    put('RMA 先将各任务初学分数除以同 seed 独立训练参照，再平均，跳过首任务。去掉一项时固定其他项与参照。下表的“跨过 1”指某方法在至少一次删项后，平均比值相对 1 的方向反转。\n')
    rows=[]
    for k,q in d['rma'].items():
        sc,tag=k.rsplit('_',1);z=q['sensitivity']
        flip=[m for m,r in z['leave_one'].items() if r['crossings']]
        labels={'seq-prostate':'Domain','seq-mmwhs':'Class','seq-taskincre':'Organ'}
        name=labels[sc]+(' 原组' if tag=='legacy' else ' 适配组')
        rows.append([name,' ＞ '.join(q['standalone']['order']),f"{z['rank_changed']}/{z['terms']}",'、'.join(flip) or '无'])
    table(['组别','RMA 均值排序','删项后换序','跨过 1 的方法'],rows)
    p=d['rma']['seq-prostate_legacy'];v=p['standalone'];zz=v['pairs']['ewc_on-sgd']
    put(f"六域原组 SGD 为 {v['arms']['sgd']['mean']:.6f}，EWC 为 {v['arms']['ewc_on']['mean']:.6f}。EWC − SGD 的同 seed 差为 {zz['mean']:+.6f}，穷举 3,125 个五 seed 有放回样本的 95% 区间为 {interval(zz,'seed_95',6)}。SGD 与 EWC 排第一的频率分别为 {pct(v['resampled_seed_first']['sgd'])} 和 {pct(v['resampled_seed_first']['ewc_on'])}。六域独立参照和代码常量最大差 {p['sensitivity']['reference_max_absolute_gap_pp']:.2f} 点。替换常量后该组总体均值排名未变。\n")
    q=d['fwt']['ResUNet legacy']
    rows=[]
    for m in ['sgd','ewc_on','er','lwf']:
        rows.append([m]+[pm(q[k]['arms'][m]) for k in ['efwt','absolute','implied_reference']])
    table(['旧六域','E-FWT','未来域绝对 Dice','反推的加权参照'],rows)
    v=q['efwt']['pairs']['er-sgd']
    put(f"旧日志缺少逐域零阶段分数。该表第三个数值列仅由“未来域绝对均值减 E-FWT”反推。它在同一 seed 内几乎为常数，在不同 seed 间大幅变化。ER − SGD 的 E-FWT 差为 {pm(v)} 点，配对 seed 区间为 {interval(v,'seed_95')}。单方法的跨 seed 波动包含共享参照的波动。\n")
    put('每域内按原样本量有放回抽取病例。各方法、阶段、顺序共用同一抽样索引。整心同一病例的七类同时抽取。病例固定和 seed 固定的两种边际区间与交叉区间分开。五个 seed 的穷举有放回抽样用于排名敏感性，不能增加原始样本量。各项区间均为描述性统计，未校正多重比较。每个域只有 3–8 个前列腺病例，不能据此推断未采样中心的效果。\n')
def manifest():
    put('## 5　运行与核验\n')
    if exists('execution'):
        z=data('execution')
        put(f"一张 GPU，共用时钟下总历时 {z['seconds']/3600:.2f} 小时。运行目录核验时占用 {z['allocated_at_audit_bytes']/1e9:.3f} GB。顺序训练实际拟合 {z['order_stages_fitted']} 个阶段，共享 {z['order_stages_shared']} 个同条件首段，使用历史序列 {z['archive_order_sequences']} 条。另有 LwF 25 个续训阶段。占用量按数据盘分配块统计，不含实验前已有的只读资产。\n")
        if z.get('tail_runs'):put('LwF 修复读出结束后，两个队列在同卡分工，末批只提前处理 seed 5 的 6 条序列。已对所有新训练条目的完成事件排重。原序时间判据仍累计各条训练时长。\n')
        if z.get('failed_queues'):put(f"记录了 {z['failed_queues']} 次未通过的 Class 局部来源校验，均在旧权重的只读阶段停止。双划分核对结果见 2.2 节。这些停止没有消耗新的训练名额。\n")
        rows=[]
        for k,name in [('medical','医学适配'),('ordering','域顺序'),('repaired','Organ 修复')]:
            v=data(k+'_matrices')
            rows.append([name,v['stage_task_cells'],v['numeric_checks'],f"{v['max_error']:.2g}"])
        table(['复算对象','阶段与任务组合','数值检查数','最大复算差'],rows)
        put('从整数计数按病例逐项复算，并用显式抽样索引交叉核对主终点区间。Class 单独核对整心七类的平均和体素计数。逐病例输入和模型权重保留在受控数据盘。\n')
    if exists('splits'):put('- [Class 局部标签的逐 seed 来源对照](tables/class_split.csv) · [同划分完整统计](summary/splits.json)')
    put('- [分组分数与三种区间](tables/scores.csv) · [配对差与胜平负](tables/paired.csv) · [逐 seed 数据](tables/seeds.csv)')
    put('- [各阶段和物理域分数](tables/stage_scores.csv) · [排名稳定性](tables/ranking.csv) · [穷举排名与顺序差异](summary/stability.json)')
    put('- [归档有效性](summary/integrity.json) · [运行协议](协议.md) · [时间与复用规则](执行补记.md) · [复现说明](README.md)')
if __name__=='__main__':
    start();medical();anomaly();ordering();historical();manifest()
    Path('结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('report',len(lines))
