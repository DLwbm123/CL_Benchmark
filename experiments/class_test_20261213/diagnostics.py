"""Rebuild the archive and training diagnostics from aggregate data only."""
import sys, math, statistics as st
from pathlib import Path as P
root=P.cwd()
sys.path.insert(0,str(root/'src'))
from analyse import as_json, csvout, rank, collect, stats, per_seed
from mapping import PAPER,SHORT,METRICS,track
def label(g):
    return {'lwf':'LwF 原始','lwf_repaired':'LwF 修复','dan_matched':'DAN 对应控制器','sgd':'Non-CL'}.get(g,SHORT.get(g,g))
def fmt(x,places=2,sign=False):
    if x is None:return '—'
    if abs(x)<.5*10**(-places):x=0
    return (f'{x:+.{places}f}' if sign else f'{x:.{places}f}').replace('-','−')
def pm(arr,places=2):
    return fmt(st.mean(arr),places)+(' ± '+fmt(st.stdev(arr),places) if len(arr)>1 else '')
def table(out,headers,items):
    out+=['| '+' | '.join(headers)+' |','|---|'+'---:|'*(len(headers)-1)]
    for r in items:
        assert len(r)==len(headers),r
        out.append('| '+' | '.join(str(q) for q in r)+' |')
    out.append('')
def line(out,msg):out.extend((msg,''))
def A(q):return st.mean(st.mean(row[3:]) for row in q['per_seed'])
def section_data():
    groups,values=collect(as_json(root/'aggregates.json'))
    return groups,values,stats(values)

def archive_report():
    data=as_json(root/'inventory.json')
    ar=data['archive'];audit=data['retention']
    groups,values,s=section_data()
    compare=[g for g in PAPER if g!='lwf']+['lwf','lwf_repaired']
    assert len(compare)==17 and len(data['header'])==80
    parity=data['projection_parity']
    keyorder=['gpm','ewc_on','si','lwf','lwf_repaired','sgd','gss_ml','er_ml','gem_ml','agem_ml','der_ml','derpp_ml','fdr_ml','pnn','dan','dan_matched','plop','mib']
    output=[];rows=[]
    for key,z in audit.items():
        n=z['n']
        if key!='dan_matched':
            assert abs(A(z)-s[key]['A-Dice']['mean'])<1e-7
            assert abs(z['topline']-s[key]['foreground']['mean'])<1e-7
        assert abs(z['topline']-(5*z['whole_old']+2*z['whole_new'])/7)<1e-8
        assert 0<=z['active_overlaps']<=z['old_nonempty']<=45*n
        trans=[q[0] for q in z['means']]
        rows.append([key,label(key),n,A(z),*trans,trans[3]-trans[0],trans[4]-trans[2],z['means'][3][1],z['means'][4][1],
                     z['whole_old'],z['whole_new'],z['topline'],z['wcd'],z['active_overlaps'],z['old_nonempty'],45*n,*z['whole_fg']])
    csvout(root/'tables/retention.csv',['group','method','n','A-Dice','d11','d21','d22','d31','d32','d33',
          'd31-d11','d32-d22','d31_fg','d32_fg','old5','new2','foreground','WCD','old_positive_intersection',
          'old_nonempty_prediction','old_n','myo','la','lv','ra','rv','ao','pa'],rows)
    tags=[]
    for z in data['header']:
        tags.append([label(z['group']),z['seed'],z['complete_count'],','.join(z['flags']),','.join(z['multi']),
                     ','.join(z['batch']),','.join(z['replay']),*z['bn'],*z['finite']])
    csvout(root/'tables/config_audit.csv',['method','seed','matching_complete_headers','mib','multihead','batch_size',
           'logged_replay_batch_size','bn_1','bn_2','bn_3','finite_1','finite_2','finite_3'],tags)
    extras=[]
    for q in data['auxiliary']:
        d=q['d']
        partial=[v for t,r in enumerate(d) for v in (r if r else [None]*(t+1))]
        extras.append([q['method'],q['variant'],q['multihead'],q['declared_seed'],q['mib'],q['epochs'],q['training_end'],
                       *partial,st.mean(d[2]) if d[2] else None,q['old'],q['new'],q['fg'],q['wcd'],
                       ' / '.join('T'+str(int(k)+1)+' '+v for k,v in q['errors'].items())])
    csvout(root/'tables/other_archives.csv',['method','variant','multihead','declared_seed','mib','epochs','training_end',
          'd11','d21','d22','d31','d32','d33','A-Dice','old5','new2','foreground','WCD','errors'],extras)
    old=audit['gpm'];single=audit['gpm_unnumbered']
    multi=next(q for q in data['auxiliary'] if q['method']=='gpm' and q['variant']=='test')
    line(output,'# GPM 与其他 Class-CL 方法异常核查')
    line(output,'固定权重复测和后续配对重训分开报告。[配对重训协议](增补协议.md)　·　[逐组保留情况](tables/retention.csv)　·　[训练日志和检查点](tables/config_audit.csv)　·　[其他归档](tables/other_archives.csv)')
    line(output,'## GPM 从第二个任务开始丢失旧类')
    line(output,f"五个编号的末轮 A-Dice 为 **{fmt(A(old))}%**。旧五类在整心测试中有 {old['old_nonempty']}/225 个非空预测，{old['active_overlaps']}/225 个预测和对应真值有交集。225 是 5 个 seed × 9 例 × 5 个结构的组合数，独立患者共 9 例。新两类仍有 {fmt(old['whole_new'])}% 的前景 Dice。")
    table(output,['局部目标','刚学完','学完任务 2','学完任务 3','末轮前景','全背景参考'],
          [[name,fmt(old['means'][a][0]),fmt(old['means'][b][0]) if b is not None else '—',fmt(old['means'][c][0]),fmt(old['means'][c][1]),fmt(old['means'][c][3])]
          for name,a,b,c in [('任务 1',0,1,3),('任务 2',2,2,4),('任务 3',5,None,5)]])
    line(output,'逐类表按生成脚本的整心标签编号排列，依次为 MYO、LA、LV、RA、RV、AO、PA。局部任务沿用含背景的体积 Dice。全背景参考按每例的全部像素都预测成背景重新计算，前景项为零。局部任务会屏蔽未开放的通道，整心评估则在全部八个通道之间竞争。WCD 会给逐切片的空类匹配记满分。即使模型没有分出旧类，WCD 也可能较高。')
    table(output,['GPM 归档','次数','A-Dice','旧五类','新两类','七类前景','WCD'],[
        ['编号单头 CE',5,fmt(A(old)),*[fmt(old[k]) for k in ['whole_old','whole_new','topline','wcd']]],
        ['无编号 ml 单头',1,fmt(A(single)),*[fmt(single[k]) for k in ['whole_old','whole_new','topline','wcd']]],
        ['test 多头 CE',1,fmt(st.mean(multi['d'][2])),*[fmt(multi[k]) for k in ['old','new','fg','wcd']]]])
    line(output,'编号权重都能严格加载且参数有限。每个任务 150 轮，每轮 188 批，另有 1 次训练模式特征提取。五个编号首层 BN 的累计更新数都为 28,201、56,402、84,603。无编号 ml 权重缺少可核实的对应训练日志，不能确认损失或种子。test 是多头训练记录的目录名，训练日志记录的种子为 1。两个单例均未并入五次结果。')
    line(output,f"用项目原始 GPM 模型对 seed 1 逐图推理。和批量入口相比，六个局部单元的最大绝对差为 {parity['max_diff']:.6f} 个百分点，WCD 差为 {parity['wcd_diff']:.6f} 个百分点，整心前景差为 {parity['fg_diff']:.6f} 个百分点。未发现足以解释低分的批处理或权重加载差异。")
    line(output,'## 其他方法是否出现相同现象')
    from retention_figure import generate
    generate(root)
    line(output,'![逐器官整心前景 Dice 及局部任务评分](retention.svg)')
    line(output,'单位为百分制。d11 和 d22 是刚完成各自任务的分数，d31 和 d32 来自第三个任务结束后的同一目标。旧五类和新两类均为整心前景体积 Dice。交集数只统计旧五类，不是独立重复次数。')
    show=[]
    for key in keyorder:
        z=audit[key]
        show.append([label(key),z['n'],fmt(A(z)),fmt(z['means'][0][0])+' → '+fmt(z['means'][3][0]),
                     fmt(z['means'][2][0])+' → '+fmt(z['means'][4][0]),fmt(z['whole_old']),fmt(z['whole_new']),
                     f"{z['active_overlaps']}/{45*z['n']}"])
    table(output,['方法','n','A-Dice','任务 1','任务 2','旧五类','新两类','有交集'],show)
    line(output,'**EWC、SI、LwF。** 三个方法的原始编号训练日志均显示通用无偏交叉熵（UCE）开关关闭。EWC 与 SI 在此数据集上还排除了分类器的正则项。GPM 也只投影非分类卷积梯度，不约束分类头和 BN。EWC、SI、Non-CL 和已修复的 LwF 在整心评测中均无旧类正确交集。三种机制的实现不同，不能仅凭相似的失败现象归为同一个原因。')
    line(output,'原 LwF 的 seed 1–4 在阶段 2 和 3 含非有限状态，seed 5 的结果独立保留。另一个历史 ml 单例的 A-Dice 为 '+fmt(A(audit['lwf_unnumbered']))+'，对应训练配置不完整。EWC 的 ml 单例有 UCE 训练记录，A-Dice 为 '+fmt(A(audit['ewc_on_unnumbered']))+'。这些单例不补种子，不替代修复版。')
    checks=data['selection']
    assert len(checks)==3 and all(q['selection_old']==0 and q['replay_old']>0 for q in checks)
    line(output,'**GSS。** 已开启 UCE，但旧五类 Dice 仅 '+fmt(audit['gss_ml']['whole_old'])+'。缓存筛选使用当前任务的损失，会把属于过去任务的标签归并到背景。合成输入保持图像和网络不变，分别把任务 1 或任务 2 的旧标签区域改为背景，三次检查的筛选梯度差范数均为零。改为当前类时，差范数为 '+fmt(min(q['selection_current'] for q in checks),3)+' 至 '+fmt(max(q['selection_current'] for q in checks),3)+'。真正回放时用另一种损失，旧标注与全背景的差范数大于零。证明了两条代码路径处理旧标签的差异，尚未隔离其对最终分数的因果影响。')
    d=audit['dan'];dm=audit['dan_matched']
    line(output,f"**DAN。** 局部任务使用各自的控制器，原整心入口让三个输出头都使用控制器 0。仅把控制器改为与输出头一致，七类前景从 {fmt(d['topline'])} 到 {fmt(dm['topline'])}，新两类从 {fmt(d['whole_new'])} 到 {fmt(dm['whole_new'])}，WCD 从 {fmt(d['wcd'])} 到 {fmt(dm['wcd'])}。没有更换局部指标或主表入口。PNN 的背景合并保留单图维度并与原单图输出核对。")
    line(output,'**MiB 和 PLOP。** MiB 在自己的任务切换路径设置 UCE，通用开关为 False 不能判为漏用。PLOP 有单独的伪标签及损失逻辑。PNN、DAN 使用任务相关模块，Non-CL 是普通顺序训练，均不直接套用回放方法的开关判据。')
    line(output,'**补充方法。** HAL 的两个五次版本任务 1 刚学完时均高于 80，之后连新任务的局部分数也接近全背景参考。两个版本的七类前景分别为 '+fmt(audit['hal']['topline'])+' 和 '+fmt(audit['hal_ml']['topline'])+'。这与主要丢失旧类的情形有区别，具体根因未确定。额外医学方法按实际完成的五次或四次记录单列，不进入原始排名。')
    line(output,'## 补充方法和标签映射')
    check=as_json(root/'classifiers.json')
    assert len(check)==45 and sum(len(row['stages']) for row in check)==134
    class_rows=[];visible=[]
    for nm in sorted({r['method'] for r in check}):
        g='extra_'+nm
        records=[x for x in check if x['method']==nm]
        final=[r['final'] for r in records if r['final']]
        assert len(final)==s[g]['A-Dice']['n']
        average=[st.mean(f['dice'][i] for f in final) for i in range(3)]
        nz=[sum(f['nonempty'][i] for f in final) for i in range(3)]
        assert abs((average[0]*3+average[1]*2)/5-audit[g]['whole_old'])<1e-7
        assert abs(average[2]-audit[g]['whole_new'])<1e-7
        visible.append([label(g),len(final),fmt(s[g]['A-Dice']['mean']),*[fmt(v) for v in average],str(nz[2])+'/'+str(18*len(final))])
        for record in records:
            for z in record['stages']:
                assert z['including_bg']==[4,6,8][z['stage']-1]
                class_rows.append([label(g),record['seed'],z['stage'],z['stored'],z['including_bg'],
                    record['batch'],record['epochs'],record['lr'],record['incremental_lr'],
                    min(z['new_head_l2']) if z['new_head_l2'] else None,
                    *(record['final']['dice'] if z['stage']==3 else [None]*3),
                    *(record['final']['nonempty'] if z['stage']==3 else [None]*3)])
    csvout(root/'tables/classifier_checks.csv',['method','seed','stage','stored_seen','seen_including_background','batch_size','epochs','lr',
        'configured_incremental_lr','min_new_row_weight_change_l2','fg_group_1','fg_group_2','fg_group_3',
        'nonempty_group_1','nonempty_group_2','nonempty_group_3'],class_rows)
    table(output,['方法','末轮次数','局部 A-Dice','整心最初三类','整心中间两类','整心最后两类','新两类非空预测'],visible)
    line(output,'9 个补充方法的 134 个可用阶段都通过输出通道核对。CIT 和 CLIP-CIS 的记录只计前景，其他方法计入背景，统一后应依次为 4、6、8。CLIP-CIS 的文本类别顺序与数据生成脚本一致。LGKD 的 seed 2 训练记录止于第三阶段，没有该阶段的 checkpoint，其余四次独立保留。')
    end_rows=[q['stages'][2]['new_head_l2'] for q in check if q['method']=='ldka']
    assert len(end_rows)==5 and min(min(r) for r in end_rows)>0
    assert sum(q['final']['nonempty'][2] for q in check if q['method']=='ldka')==0
    line(output,'**LDKA、EWF、PCDD。** LDKA 的第三阶段开放了全部八通道，两个新分类器权重行较第二阶段都发生变化，但最后两类在 90 个种子、患者与结构组合中都没有非空预测。EWF 的最初三类保留较多，后四类较低。PCDD 则在最初三类明显失分。这些检查排除了通道数量不足，尚不能确定新类得分或旧类保留率低的具体原因。见[逐阶段分类头检查](tables/classifier_checks.csv)。')
    line(output,'## 归档配置的差异')
    pairs=[]
    for g in ('er','gem','agem','der','derpp','fdr','gss','agem_r','hal'):
        alt=g+'_ml'
        a,b=map(lambda key:s[key]['A-Dice']['mean'],(g,alt))
        wins=sum(values[alt][i]['A-Dice']>values[g][i]['A-Dice'] for i in range(1,6))
        pairs.append([label(alt),fmt(a),fmt(b),fmt(b-a,2,True),str(wins)+'/5',fmt(audit[g]['whole_old']),fmt(audit[alt]['whole_old'])])
    table(output,['方法','常规 A-Dice','ml- A-Dice','差值','ml- 较高','常规旧五类','ml- 旧五类'],pairs)
    line(output,'这里是两套历史配置的对照。训练版本、损失和回放批量可能同时变化，表中的差值不等于无偏损失的单独贡献。按归档代码，ER、AGEM、DER++ 在启用 UCE 时把回放小批量设为 1。AGEM 第 2–5 个编号还各有两种初始批量日志，不能仅用文件夹或日志头确定每次历史运行的实际执行版本。GEM 在容量 32 时请求整个缓冲区，再按任务分组。GSS、DER、FDR 的配置批量为 8。GPM 的 16 张是当前任务投影样本，不是持续回放批量。')
    line(output,'## 完整性与证据范围')
    line(output,f"传统方法的 {ar['groups']} 组历史目录中找到 {ar['found']} 个阶段文件。严格核验可评分 {ar['verified']['stages']} 个，{ar['nonfinite']} 个非有限，另有 {ar['unavailable']} 个阶段未保存。这一计数包含未编号变体，不含额外医学方法的检查点或此前修复的续训结果。单图诊断没有算作新 seed。")
    line(output,'非有限文件包括原 LwF 的 8 个阶段、无编号 AGEM 的两个阶段、无编号 AGEM-R 的末阶段。EWC 的 pl、pl_0、pl_1 三组归档都缺少第三阶段。编号的 AGEM 主比较与这些坏文件分开。另有一份仅训练 1 轮的部分标注 joint，保留真实训练长度。全监督 JointTrain 需要每例同时标注七类，不以该记录代替。')
    line(output,'实现核查基于归档代码及对应训练日志。通用 UCE 开关见 utils/training.py 第 385 行。GPM 投影在 models/gpm.py 第 255 行，EWC 和 SI 的分类头排除逻辑分别在 models/ewc_on.py 第 46 行和 models/si.py 第 48 行。GSS 筛选和回放见 models/gss.py 第 39–69 行、utils/gss_buffer.py 第 41 行及 models/utils/loss.py 第 175 行。DAN 整心入口见 models/dan.py 第 273–288 行。历史权重没有保存全部优化器状态或子空间基，不能仅从权重证明当时每个步骤的实现。')
    (root/'GPM异常核查.md').write_text('\n'.join(output).rstrip()+'\n',encoding='utf8')

def pair_report():
    archive=as_json(root/'inventory.json')['retention']['gpm']
    raw=as_json(root/'pairs.json')
    groups,results,base=section_data()
    ref=groups['rma']
    scores=raw['scores']
    metrics=['A-Dice','old','new','foreground','BWTR','RMA','WCD']
    titles=dict(zip(metrics,('A-Dice','整心旧五类','整心新两类','整心七类','BWTR','RMA','WCD')))
    original=[g for g in PAPER if base[g]['A-Dice']['complete']]
    assert len(original)==15 and set(scores)=={'ce','uce'}
    assert raw['checks']['whole']==10 and raw['checks']['cells']==60
    columns=('d11','d21','d22','d31','d32','d33')
    def cells(z):return [v for row in z['d'] for v in row]
    values={};csv_rows=[]
    for b in ['ce','uce']:
        runs=scores[b]['runs']
        assert [q['seed'] for q in runs]==list(range(1,6))
        v=values[b]={k:[] for k in metrics+list(columns)}
        for q in runs:
            i=q['seed']
            r=q['metrics']
            assert all(math.isfinite(r[m]) for m in metrics)
            assert abs((r['old']*5+r['new']*2)/7-r['foreground'])<1e-7
            d=per_seed(dict(group='paired_'+b,d=q['d'],wcd=r['WCD'],fg=r['foreground']),ref[i])
            assert all(abs(d[k]-r[k])<1e-7 for k in d)
            for k in metrics:v[k].append(r[k])
            for k,val in zip(columns,cells(q)):v[k].append(val)
            csv_rows.append([b,i,*cells(q),*[r[k] for k in metrics]])
        assert abs(st.mean(v['old'])-scores[b]['diagnosis']['whole_old'])<1e-8
        assert abs(st.mean(v['new'])-scores[b]['diagnosis']['whole_new'])<1e-8
    assert all(abs(a-b)<1e-8 for a,b in zip(values['ce']['d11'],values['uce']['d11']))
    csvout(root/'tables/paired_seeds.csv',['branch','seed',*columns,*metrics],csv_rows)
    paired=raw['paired']
    diff={k:[b-a for a,b in zip(values['ce'][k],values['uce'][k])] for k in values['ce']}
    for k,r in paired.items():
        assert max(abs(a-b) for a,b in zip(diff[k],r['paired']))<1e-7
        assert abs(st.mean(diff[k])-r['difference'])<1e-7 and abs(st.stdev(diff[k])-r['sd'])<1e-7
        assert sum(d>0 for d in diff[k])==r['wins']
    differences=[];hyp={}
    for k in metrics:
        r=paired.get(k,{})
        ranks=[]
        if k in METRICS:
            old={g:base[g][k]['mean'] for g in original}
            ranks.append(rank(old)['gpm'])
            for b in ('ce','uce'):
                alt=dict(old,gpm=st.mean(values[b][k]))
                ranks.append(rank(alt)['gpm'])
        hyp[k]=ranks or [None]*3
        differences.append([k,st.mean(values['ce'][k]),st.stdev(values['ce'][k]),st.mean(values['uce'][k]),
            st.stdev(values['uce'][k]),st.mean(diff[k]),st.stdev(diff[k]),sum(d>0 for d in diff[k]),
            *r.get('crossed',[None]*2),*r.get('leave_seed',[None]*2),*r.get('leave_case',[None]*2),*hyp[k]])
    csvout(root/'tables/paired_differences.csv',['metric','ce_mean','ce_sd','uce_mean','uce_sd',
        'mean_uce_minus_ce','sd_uce_minus_ce','positive_pairs','crossed_p025','crossed_p975',
        'leave_one_seed_min','leave_one_seed_max','leave_one_case_min','leave_one_case_max',
        'archive_rank','hypothetical_ce_rank','hypothetical_uce_rank'],differences)
    training=raw['training']
    assert len(training)==25 and {z['position'] for z in training}==set(range(1,26))
    assert all(z['complete'] and z['bn']==z['stage']*28201 and z['updates']==150*188 for z in training)
    assert {(z['branch'],z['stage'],z['seed']) for z in training}=={(br,t,i) for i in range(1,6) for br,t in [('common',1),('ce',2),('ce',3),('uce',2),('uce',3)]}
    bases=[];training_rows=[]
    for row in training:
        detail=row['basis']
        assert len(detail)==(19 if row['stage']<3 else 0)
        for i,r in enumerate(detail,1):
            assert r['rank']==r['previous']+r['added']<=r['dim'] and r['orthogonality']<2e-5
            bases.append([row['branch'],row['seed'],row['stage'],i,r['dim'],r['previous'],r['added'],r['rank'],r['covered'],r['orthogonality']])
        training_rows.append([row[k] for k in ('position','branch','seed','stage','epochs','updates','bn','initial_loss','last_loss','seconds','peak_mib')])
    assert len(bases)==15*19
    csvout(root/'tables/training.csv',['order','branch','seed','stage','epochs','optimizer_steps','bn_updates',
            'epoch_1_loss','epoch_150_loss','seconds','peak_reserved_MiB'],training_rows)
    csvout(root/'tables/subspaces.csv',['branch','seed','stage','layer','dim','previous','added','rank','covered','orthogonality_error'],bases)
    def bounds(r,places=2):return '['+', '.join(fmt(z,places,True) for z in r)+']'
    def rankstr(k):return ' → '.join(f'{x:g}' for x in hyp[k])
    def delta(k):return fmt(st.mean(diff[k]),4 if k=='RMA' else 2,True)
    out=[]
    line(out,'# Class-CL 的 GPM 配对重训')
    line(out,'[训练前确定的增补协议](增补协议.md)　·　[原始归档核查](GPM异常核查.md)　·　[各 seed 结果](tables/paired_seeds.csv)　·　[配对差值](tables/paired_differences.csv)')
    main=paired['A-Dice']
    line(out,f"**同一批 9 例测试患者，5 组配对。** 常规交叉熵（CE）的 A-Dice 为 {pm(values['ce']['A-Dice'])}%，无偏交叉熵（UCE）为 {pm(values['uce']['A-Dice'])}%，差值 **{delta('A-Dice')} 个百分点**。{main['wins']}/5 对为正。按训练种子和患者同时重采样，差值的 95% 百分位区间为 {bounds(main['crossed'])} 个百分点。")
    line(out,f"整心旧五类 Dice 变化 {delta('old')} 个百分点，新两类变化 {delta('new')} 个百分点，七类前景变化 {delta('foreground')} 个百分点。局部任务末轮 d33 的变化为 {delta('d33')} 个百分点。WCD 变化 {delta('WCD')} 个百分点。局部通道限制、逐切片空类匹配和全体积前景评估的定义不同。")
    from paired_figure import generate
    generate(root)
    line(out,'![两种损失函数的五个配对、整心表现和逐阶段数据](paired.svg)')
    line(out,'## 1　损失函数对比')
    table(out,['指标','CE','UCE','UCE 减 CE','正差对数','患者和种子重采样区间'],[
         [titles[k],pm(values['ce'][k],4 if k=='RMA' else 2),pm(values['uce'][k],4 if k=='RMA' else 2),
          delta(k),str(sum(v>0 for v in diff[k]))+'/5',bounds(paired[k]['crossed']) if k in paired else '—'] for k in metrics])
    line(out,'表中均值 ± 样本标准差按 5 个种子汇总。RMA 用比值，BWTR 用相对百分数，其他项目为百分制 Dice。每个 seed 先计算 3 个局部任务的末轮均值。整心前景在完整的患者体积上等权平均器官。表中差值始终为 UCE 减 CE。')
    table(out,['seed','CE A-Dice','UCE A-Dice','差值','CE 旧五类','UCE 旧五类','CE 新两类','UCE 新两类'],
        [[str(i+1),fmt(values['ce']['A-Dice'][i]),fmt(values['uce']['A-Dice'][i]),fmt(diff['A-Dice'][i],2,True),
          *[fmt(values[b][k][i]) for k in ('old','new') for b in ('ce','uce')]] for i in range(5)])
    line(out,'## 2　局部任务表现与遗忘')
    table(out,['版本','d11','d21','d22','d31','d32','d33','d31−d11','d32−d22'],
        [[tag,*[fmt(x) for x in a],fmt(a[3]-a[0],2,True),fmt(a[4]-a[2],2,True)] for tag,a in [
            ('归档 CE',[z[0] for z in archive['means']]),('重训 CE',[st.mean(values['ce'][k]) for k in columns]),
            ('重训 UCE',[st.mean(values['uce'][k]) for k in columns])]])
    line(out,'dij 表示学完第 i 个任务后在第 j 个局部任务上的 Dice。两支从完全相同的新训练第一阶段模型和投影基出发。第 2、3 个任务按各自的损失更新。末轮比较包含损失改变后对后续投影子空间的影响。')
    table(out,['版本','旧五类有交集','整心旧五类','整心新两类','整心七类','WCD'],
      [[tag,str(z['active_overlaps'])+'/225',fmt(z['whole_old']),fmt(z['whole_new']),fmt(z['topline']),fmt(z['wcd'])]
       for tag,z in [('归档 CE',archive),('重训 CE',scores['ce']['diagnosis']),('重训 UCE',scores['uce']['diagnosis'])]])
    line(out,'交集数对应 5 个种子 × 9 例 × 5 个旧类的非零交集组合。它只描述模型是否仍能命中目标，不能作为独立样本数。')
    line(out,'## 3　放回同一方法集合的名次敏感性')
    table(out,['指标','归档','重训 CE','重训 UCE','归档 → CE → UCE 名次'],
      [[k,fmt(base['gpm'][k]['mean'],4 if k=='RMA' else 2),
        *[fmt(st.mean(values[b][k]),4 if k=='RMA' else 2) for b in ('ce','uce')],rankstr(k)] for k in METRICS])
    line(out,'仅改变 GPM 对应值，其余 14 种方法固定为同一测试集的归档复测。表中三种版本逐次单独参与排序，其余方法的训练设定仍有差异。原始排名保持不变。')
    line(out,'## 4　可靠性和复现范围')
    line(out,f"删去任意一个训练 seed 后的平均 A-Dice 差异范围为 {bounds(main['leave_seed'])}。删去任意一例测试患者后为 {bounds(main['leave_case'])}。20,000 次重采样使用同一批患者和训练编号，保持两支及三个任务的配对。样本量较小，这些区间用于描述敏感性。")
    line(out,'每个任务 150 轮，每轮 188 个小批量，SGD 学习率从 0.008 到 0.004。5 个共享首阶段和 20 个后续阶段共 705,000 次更新。验证集与测试集均不参与训练、阈值选择或模型选择。全部 25 个训练阶段结束后读入固定测试集，用 FP32 重新加载和评估 60 个局部单元及 10 个整心末轮输出。每对共用第一阶段，重复读回不增加独立种子数。')
    line(out,'投影以 16 张当前任务训练图的特征为基础。按项目的窗口和尾部零列构造中心化协方差，用对称特征分解按能量降序选择方向，投影 19 个卷积的梯度。原实现使用未显式排序的通用特征分解。数值实现、训练样本顺序和旧运行环境存在差异，归档与重训 CE 的差距不能全部归因于损失。CE 与 UCE 两支共同使用相同的新实现。')
    proj=raw['projection'];device=raw['graph']
    line(out,f"原实现的单步优化器对照中，最大参数或缓冲差为 {max(r['parameters'] for r in proj['optimizer']):.3g}。分块协方差与直接构造矩阵的最大绝对差为 {proj['moment_max_abs']:.3g}。GPU 图重放与逐步执行的最大参数或缓冲差为 {device['graph_vs_eager']:.3g}。训练时使用 BF16 卷积混合精度，参数、损失和梯度投影采用 FP32。")
    line(out,'本轮由已观察到的低分触发，在同一测试集上做事后诊断，测试病例之前已有评分。不能据此认定历史某份无编号权重就是特定训练版本，也不能把本次结果称为全新外部验证。')
    line(out,'[运行摘要](tables/training.csv)　·　[每层投影子空间](tables/subspaces.csv)　·　[原有测试集结果](测试集结果.md)')
    (root/'GPM配对重训.md').write_text('\n'.join(out).rstrip()+'\n',encoding='utf8')
if __name__=='__main__':
    archive_report()
    if (root/'pairs.json').is_file():pair_report()
