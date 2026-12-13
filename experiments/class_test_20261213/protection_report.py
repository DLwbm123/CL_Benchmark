"""Validate and render the fixed-scope comparisons from safe, aggregate inputs."""
import math
import statistics as st
from diagnostics import (root,as_json,csvout,section_data,per_seed,rank,PAPER,
                         fmt,pm,line,table)
from search_spec import FIXED,LEVELS,OTHER,ORDER,OPTIONS,decide,shortlist,summarize
from scope_figure import draw
from lock_scope import preference
from retention_figure import generate

NAMES={'CE':'19 层，普通 CE','E':'仅编码器和桥接层','F':'再加解码器，参照',
       'A':'F 加全部分类行','O':'F 加旧前景行','B':'F 冻结 BN 仿射参数',
       'L':'F 固定旧前景行','R':'未中心化、按卷积采样','RB':'R 冻结 BN 仿射参数',
       'RBA':'RB 加全部分类行','RBO':'RB 加旧前景行',
       **{key:'F 阈值 '+str(OPTIONS[key].tau) for key in LEVELS}}
METRIC=('A-Dice','old','new','foreground','BWTR','RMA','WCD')
COLUMNS=('d11','d21','d22','d31','d32','d33')
ORGANS=('MYO','LA','LV','RA','RV','AO','PA')
SEEDS=range(1,6)
def check(x,y,tol=1e-7):
    assert math.isfinite(x) and math.isfinite(y) and abs(x-y)<tol,(x,y)
def bounds(lohi):return '['+', '.join(fmt(x,2,True) for x in lohi)+']'
def sign(x):return fmt(x,2,True)
def gap(x,y):return sign(st.mean(x)-st.mean(y))
def write(name,names,items):
    csvout(root/'tables'/(name+'.csv'),names,items)

def check_search(search,amendment):
    lock=search['decision']
    scores={}
    for z in search['validation']:
        key,i=z['setting'],z['seed']
        assert z['split']=='val' and (key,i) not in scores and i in SEEDS
        assert len(z['local'])==len(z['foreground'])==3
        assert all(0<=q<=100 for q in z['local']+z['foreground'])
        check(z['A'],st.mean(z['local']))
        check(z['d33'],z['local'][2])
        check(z['fg'],st.mean(z['foreground']))
        scores[key,i]=z
    groups={tuple(keys) for keys in search['groups_run']}
    assert groups<={LEVELS,OTHER}
    completed=set(FIXED)
    need={(k,i) for k in FIXED for i in SEEDS}
    selection={p:r for p,r in scores.items() if p[1]<=3}
    for group in (LEVELS,OTHER):
        if group not in groups:continue
        completed.update(group)
        need.update((k,i) for k in group for i in (1,2))
        need.update((k,3) for k in shortlist(selection,group))
    assert decide(selection,completed)==lock
    assert preference(list(selection.values()))==amendment
    assert amendment['original_guard_choice']==lock['best'] and amendment['selected'] in FIXED
    assert lock['final']==list(FIXED) and not groups and len(selection)==12 and len(scores)==20
    keys=lock['final']
    need.update((k,i) for k in keys for i in (4,5))
    assert need==set(scores) and 4<=len(keys)<=6
    assert not any((k,i) in selection for k in ORDER for i in (4,5))
    rows=[]
    for k in ORDER:
        for i in SEEDS:
            if (k,i) not in scores:continue
            z=scores[k,i];f=scores['F',i]
            rows.append([k,i,'selection' if i<=3 else 'confirmation',k in keys,
                         k==lock['best'],k==amendment['selected'],z['A'],z['d33'],z['fg'],
                         *z['local'],*z['foreground'],*[z[q]-f[q] for q in ('A','d33','fg')]])
    write('validation_seeds',['setting','seed','use','read_test','initial_guard_choice','chosen_by_validation_mean',
          'A-Dice','d33','task_mean_labeled_fg','local_1','local_2','local_3','fg_1','fg_2','fg_3',
          'A_delta_F','d33_delta_F','fg_delta_F'],rows)
    trials=search['trials']
    wanted={(k,i) for k,i in need if k!='F'}
    passed={}
    stages=[];ranks=[]
    for j,tr in enumerate(trials,1):
        meta=tr['meta']
        k,i=meta['setting'],meta['seed']
        p=OPTIONS[k]
        assert (k,i) in wanted and meta['complete'] and p.public()==meta['config']
        assert [z['stage'] for z in tr['stages']]==[2,3] and meta['serial']==j
        for z in tr['stages']:
            t=z['stage']
            assert (k,i,t) not in passed and z['setting']==k and z['seed']==i
            assert z['iterations']==28200 and z['seconds']>0 and z['peak_mib']>0
            assert all(math.isfinite(z[a]) for a in ('loss_start','loss_end','bn_affine_l2','bn_buffer_l2'))
            probe=z['probe'];r=z['rank'];d=z['dimension'];c=z['coverage']
            projecting=p.output in ('old','all')
            assert len(d)==len(r)==len(c)==p.features+int(projecting)
            assert all(0<=a<=b and -1e-6<=u<=1.000001 for a,b,u in zip(r,d,c))
            assert z['orthogonality']<2e-5 and probe['feature_error']<1e-4
            assert 0<=probe['average_remaining']<=1.0001 and probe['unprotected_unchanged']
            old=4 if t==2 else 6
            assert len(z['drift'])==8 and min(z['drift'])>=0
            assert probe['row_count']==dict(none=0,old=old-1,freeze_old=old-1,all=8)[p.output]
            if projecting:
                assert d[-1]==32 and probe['output_error']<1e-4
            else:assert probe['output_error'] is None
            if p.output=='freeze_old':assert max(z['drift'][1:old])==0
            if not p.bn_affine:assert z['bn_affine_l2']==0
            if t==3:
                prior=passed[k,i,2]
                assert prior['dimension']==d and all(a>=b for a,b in zip(r,prior['rank']))
            passed[k,i,t]=z
            stages.append([j,k,i,t,p.features,p.output,p.tau+.001*(t-2),p.gram,p.bn_affine,
                           z['iterations'],z['seconds'],z['peak_mib'],z['loss_start'],z['loss_end'],
                           z['bn_affine_l2'],z['bn_buffer_l2'],probe['row_count'],probe['feature_error'],
                           probe['output_error'],probe['average_remaining'],z['orthogonality'],*z['drift']])
            for idx,(a,b,u) in enumerate(zip(r,d,c),1):
                ranks.append([k,i,t,idx,'classification' if idx==20 else ('decoder' if idx>10 else 'encoder_bridge'),
                              a,b,a/b,u])
    assert set(passed)=={(k,i,t) for k,i in wanted for t in (2,3)}
    assert len(trials)==len(wanted)<=41 and len(stages)==2*len(wanted)
    checks=search['checks']
    assert checks['guard'] and checks['modes']==26 and checks['svd_gap']<1e-9
    write('scope_training',['serial','setting','seed','stage','projected_feature_layers','output',
        'tau_for_this_update','moment','learn_bn_affine','updates','seconds','peak_reserved_MiB',
        'first_loss','last_loss','bn_affine_l2','bn_buffer_l2','output_rows','feature_residual',
        'output_residual','mean_retained_gradient_ratio','orthogonality_error','bg_l2',
        *[str(x)+'_l2' for x in ORGANS]],stages)
    write('scope_subspaces',['setting','seed','stage_using_basis','layer','block',
          'rank','dimension','rank_ratio','covered_energy'],ranks)
    return scores,passed

def check_test(held,paired,lock):
    scores=held['scores'];keys=lock['final'];contrasts=held['paired']
    assert list(scores)==keys and scores['F']['runs']==paired['scores']['uce']['runs']
    count=held['checks']
    assert count['cells']==30*len(keys) and count['stages']==15*len(keys) and count['whole']==5*len(keys)
    groups,_,s=section_data()
    base={k:s[k]['A-Dice']['mean'] for k in PAPER if s[k]['A-Dice']['complete']}
    assert len(base)==15 and 'gpm' in base
    values={};runs=[];organs=[];ranks={};comparisons=[]
    for key in keys:
        obj=scores[key];v=values[key]={k:[] for k in (*METRIC,*COLUMNS)}
        assert [z['seed'] for z in obj['runs']]==list(SEEDS)
        for row in obj['runs']:
            i=row['seed'];m=row['metrics'];d=row['d']
            assert all(math.isfinite(m[k]) for k in METRIC)
            check((m['old']*5+m['new']*2)/7,m['foreground'])
            check(d[0][0],scores['F']['runs'][i-1]['d'][0][0])
            dd=per_seed(dict(group='protected',d=d,wcd=m['WCD'],fg=m['foreground']),groups['rma'][i])
            for k in dd:check(dd[k],m[k])
            cells=[a for line in d for a in line]
            for k,a in zip(COLUMNS,cells):v[k].append(a)
            for k in METRIC:v[k].append(m[k])
            runs.append([key,i,*cells,*[m[k] for k in METRIC]])
        fg=obj['whole_fg']
        assert len(fg)==7 and all(0<=a<=100 for a in fg) and 0<=obj['active_overlaps']<=225
        check(st.mean(fg[:5]),st.mean(v['old']))
        check(st.mean(fg[5:]),st.mean(v['new']))
        ranks[key]=rank(dict(base,gpm=st.mean(v['A-Dice'])))['gpm']
        organs.append([key,*fg,*[st.mean(v[k]) for k in ('old','new','foreground')],
                       obj['active_overlaps'],225,ranks[key]])
    assert set(contrasts)=={k+'-F' for k in keys if k!='F'}|{'O-A'}
    for label,z in contrasts.items():
        a,b=label.split('-')
        assert set(z)==set(METRIC[:4])
        for k,entry in z.items():
            x=[p-q for p,q in zip(values[a][k],values[b][k])]
            check(st.mean(x),entry['difference']);check(st.stdev(x),entry['sd'])
            assert len(entry['paired'])==5
            for u,y in zip(x,entry['paired']):check(u,y)
            check(sum(d>0 for d in x),entry['wins'])
            loo=[(sum(x)-d)/4 for d in x]
            for u,y in zip((min(loo),max(loo)),entry['leave_seed']):check(u,y)
            assert all(math.isfinite(q) for key in ('crossed','leave_case') for q in entry[key])
            comparisons.append([label,k,entry['difference'],entry['sd'],entry['wins'],entry['ties'],*x,
                *entry['crossed'],*entry['leave_seed'],*entry['leave_case']])
    write('scope_test',['setting','seed',*COLUMNS,*METRIC],runs)
    write('scope_structures',['setting',*ORGANS,'old5','new2','all7','old_active_overlap','old_possible',
          'conditional_rank_A'],organs)
    write('scope_pairs',['comparison','metric','difference','sd','positive','ties',*[f'seed_{i}' for i in SEEDS],
          'crossed_p025','crossed_p975','leave_one_seed_min','leave_one_seed_max',
          'leave_one_case_min','leave_one_case_max'],comparisons)
    return values,ranks

def check_moves(moves,lock,passed,scores):
    assert moves['split']=='val' and moves['settings']==['CE']+lock['final']
    records={};rows=[];transitions=((1,2),(2,3),(1,3))
    cols=('before','only_upstream','only_head','after','change','upstream','head','interaction')
    more=('background','old','new','encoder_relative','decoder_relative','bn_affine','bn_buffer')
    for z in moves['records']:
        k,i,s,t=[z[j] for j in ('setting','seed','first','last')]
        assert (k,i,s,t) not in records
        records[k,i,s,t]=z
        d=z['scores'];a=z['movement']
        x,b,c,y=[d[key] for key in cols[:4]]
        assert all(0<=v<=100 for v in (x,b,c,y))
        check(y-x,d['change']);check((b-x+y-c)/2,d['upstream']);check((c-x+y-b)/2,d['head'])
        check(y-b-c+x,d['interaction']);check(d['change'],d['upstream']+d['head'])
        assert len(a['row_l2'])==8 and all(v>=0 and math.isfinite(v) for v in a['row_l2'])
        n=3 if s==1 else 5
        assert z['classes']==n
        check(st.mean(a['row_l2'][1:n+1]),a['old'])
        if k not in ('CE','F') and t-s==1:
            q=passed[k,i,t]
            for f,g in zip(q['drift'],a['row_l2']):check(f,g,2e-5)
            for j in ('bn_affine','bn_buffer'):
                assert math.isclose(a[j],q[j+'_l2'],abs_tol=2e-5,rel_tol=1e-4)
        if k!='CE' and t==3:
            # Validation screening averages tasks equally. Here each old structure has equal weight.
            f=scores[k,i]['foreground']
            check(y,f[0] if s==1 else (3*f[0]+2*f[1])/5,1e-6)
        rows.append([k,i,s,t,n,*[d[j] for j in cols],*[a[j] for j in more],*a['row_l2']])
    assert set(records)=={(k,i,s,t) for k in moves['settings'] for i in SEEDS for s,t in transitions}
    write('validation_transitions',['setting','seed','from','to','n_old',*cols,*more,'bg_l2',
          *[k+'_l2' for k in ORGANS]],rows)
    agg={}
    for k in moves['settings']:
        for s,t in transitions:
            rec=[records[k,i,s,t] for i in SEEDS]
            agg[k,s,t]={j:st.mean(r[section][j] for r in rec)
                        for section,fields in [('scores',cols),('movement',more)] for j in fields}
    return agg

def write_report():
    search=as_json(root/'search.json')
    held=as_json(root/'heldout.json')
    pairs=as_json(root/'pairs.json')
    transitions=as_json(root/'transitions.json')
    lock=search['decision'];keys=lock['final'];amendment=as_json(root/'preference.json')
    best=amendment['selected'];original=lock['best']
    scores,passed=check_search(search,amendment)
    v,ranks=check_test(held,pairs,lock)
    changes=check_moves(transitions,lock,passed,scores)
    paired=held['paired'];checks=search['checks']
    draw(root,v,keys,paired,best,original)
    generate(root)
    out=[]
    def paragraph(t):line(out,t)
    def avg(k,m):return st.mean(v[k][m])
    def compare(label,m):return paired[label][m]['difference']
    def selected(k):
        return '采用' if k==best else ('原规则参照' if k==original else '固定对照')
    paragraph('# Class-CL 的 GPM 保护范围与选参')
    paragraph('[预先写定的保护范围与选参规则](保护范围与验证集调参协议.md)　·　[上游与分类层交叉检查规则](分类层与上游诊断协议.md)　·　[配对重训](GPM配对重训.md)　·　[归档排查](GPM异常核查.md)')
    chosen=next(r for r in amendment['comparison'] if r['setting']==best)
    paragraph('**选用 '+best+' 组，保护 19 层卷积与旧前景分类行。** 五次测试 A-Dice 为 **'+pm(v[best]['A-Dice'])+'**，整心旧五类为 '+pm(v[best]['old'])+'，新两类为 '+pm(v[best]['new'])+'。相对 F，测试 A-Dice 变化为 '+sign(compare(best+'-F','A-Dice'))+' 个百分点。采用同一配置的全部五次结果。')
    paragraph('**选择依据。** 前 3 个 seed 的验证 A-Dice 为 '+fmt(chosen['A'])+'，在四组中最高。研究者查看这三次验证结果后，决定以最高均值选择，取消九种未启动的附加搜索。原约束会保留 '+original+'。入选组的验证 d33 变化为 '+sign(chosen['gap_d33'])+' 个百分点，超过原定下降容限。这是事后调整规则，未按测试结果再次选择。[变更记录](范围确认与选项变更.md)　·　[选择依据](preference.json)')
    paragraph('**原实现保护到解码器，最后分类层可自由更新。** 单头 ResUNet 的 10 个编码和桥接卷积有 1,548,576 个权重，9 个解码卷积有 1,354,752 个权重。梯度投影约束这些层在旧输入子空间上的变化。32→8 的 1×1 分类层有 256 个权重且无偏置。BN 的 3,200 个仿射参数及运行均值和方差也会更新。')
    paragraph('**在固定保护范围对照中**，相对 19 层参照 F，去掉解码器投影的 A-Dice 变化为 '+sign(compare('E-F','A-Dice'))+' 个百分点。增加全部分类行投影为 '+sign(compare('A-F','A-Dice'))+'，仅增加旧前景行投影为 '+sign(compare('O-F','A-Dice'))+'。对应的整心旧五类变化分别为 '+'、'.join(sign(compare(k+'-F','old')) for k in ('E','A','O'))+'，新两类为 '+'、'.join(sign(compare(k+'-F','new')) for k in ('E','A','O'))+'。')
    paragraph('![保护范围与整心旧类和新类](scope.svg)')
    paragraph('## 1　四个固定对照的五次测试')
    paragraph('所有保护范围实验均在第二阶段起使用 UCE，并共享同 seed 的第一阶段。F 与配对重训中的 UCE 为同一组模型。A 约束全部 8 行，O 在第二、三阶段分别只约束旧前景第 1–3、1–5 行。行号从 0 开始，0 为背景。')
    table(out,['组','保护设置','用途','A-Dice','旧五类','新两类','七类前景','条件名次'],
        [[k,NAMES[k],selected(k),*[pm(v[k][j]) for j in METRIC[:4]],f'{ranks[k]:g}/15'] for k in keys])
    table(out,['组','BWTR','RMA','WCD','旧类有交集','d11','d22','d31','d32','d33'],
        [[k,pm(v[k]['BWTR']),pm(v[k]['RMA'],4),pm(v[k]['WCD']),str(held['scores'][k]['active_overlaps'])+'/225',
          *[fmt(avg(k,m)) for m in ('d11','d22','d31','d32','d33')]] for k in keys])
    paragraph('结果为百分数或五个 seed 均值 ± 样本标准差，RMA 为比值。dij 是学完任务 i 时在局部任务 j 上的 Dice，A-Dice 平均末行三项并计入背景。整心前景采用八通道同时竞争，先在体积内计算，再按类别和患者等权汇总。225 为 5 个 seed × 9 例患者 × 5 个旧前景类别，不能视为独立样本数。条件名次将其余 14 种方法固定在原归档测试值。')
    table(out,['组',*ORGANS],[[k,*[fmt(x) for x in held['scores'][k]['whole_fg']]] for k in keys])
    organ_delta=[a-b for a,b in zip(held['scores']['O']['whole_fg'],held['scores']['F']['whole_fg'])]
    paragraph('**旧类收益集中在第二个任务。** O 相对 F 的三个局部任务末轮变化依次为 '+'、'.join(sign(avg('O',q)-avg('F',q)) for q in ('d31','d32','d33'))+' 个百分点。整心右心房和右心室分别变化 '+sign(organ_delta[3])+'、'+sign(organ_delta[4])+' 个百分点。左心室为 '+sign(organ_delta[2])+'，主动脉和肺动脉分别为 '+sign(organ_delta[5])+'、'+sign(organ_delta[6])+'。因此旧五类均值上升并不表示所有既有结构都改善。')
    paragraph('[各 seed 与任务矩阵](tables/scope_test.csv)　·　[逐结构均值](tables/scope_structures.csv)　·　[原归档与各对照的前景图](retention.svg)')
    paragraph('## 2　保护范围的配对差异')
    paragraph('下表为前者减后者，单位为百分点。O−A 只改变分类层哪些行受投影保护。多项变化合并的设置不单独归因于其中一个部件。')
    table(out,['对照','A-Dice 变化 ± SD','提高次数','重采样 95% 区间','旧五类变化','新两类变化','七类变化'],
          [[label.replace('-','−'),sign(q['A-Dice']['difference'])+' ± '+fmt(q['A-Dice']['sd']),
            str(q['A-Dice']['wins'])+'/5',bounds(q['A-Dice']['crossed']),
            *[sign(q[m]['difference']) for m in ('old','new','foreground')]] for label,q in paired.items()])
    paragraph('重采样时保留两组、任务和同一患者对应关系，按 5 个训练 seed 与 9 名测试患者交叉抽样 20,000 次。区间只描述敏感性，未经多重比较校正。删去单一患者或 seed 的取值范围、其他指标的区间和五对原始差值见[配对明细](tables/scope_pairs.csv)。')
    paragraph('## 3　只用验证集选参')
    paragraph('每项试验用同一批验证患者，每个任务 2 例。辅助前景分数来自 8 通道竞争下该任务有标注的前景，先按类平均再按任务平均。原规则要求相对 F 的 d33 下降不超过 3 个百分点，辅助前景下降不得超过 1 个百分点。下表的约束和准入列复算原规则，最后一列标明最终选择。')
    rows=[]
    for key in ORDER:
        if not (key,1) in scores:continue
        n=3 if (key,3) in scores else 2
        q=summarize(scores,key,n)
        rows.append([key,NAMES[key],n,fmt(q['A']),sign(q['gap_A']),sign(q['gap_d33']),sign(q['gap_fg']),
                     f"{q['wins']}/{n}",'通过' if q['guard'] else '未过',
                     ('参照' if key=='F' else ('符合' if q['eligible'] else '未入选')) if n==3 else '初筛止步',selected(key)])
    table(out,['组','变化','n','验证 A-Dice','ΔA','Δd33','Δ前景','胜 F','原约束','原准入','采用情况'],rows)
    skipped=[k for k in ORDER if (k,1) not in scores]
    if skipped:paragraph('根据变更后的实验范围，取消的候选为 '+'、'.join(skipped)+'。')
    paragraph('原规则还要求验证 A-Dice 比 F 高出超过 0.25 个百分点且至少胜出 2 次。原逻辑保留在 [search.json](search.json) 的 decision.best，实际采用结果见 [preference.json](preference.json) 的 selected。两份决定均可由前三次验证分数重算。')
    rows=[]
    for key in keys:
        a=[scores[key,i]['A'] for i in SEEDS]
        f=[scores['F',i]['A'] for i in SEEDS]
        rows.append([key,fmt(st.mean(a[:3])),gap(a[:3],f[:3]),fmt(a[3]),fmt(a[4]),gap(a[3:],f[3:]),
                     gap(v[key]['A-Dice'],v['F']['A-Dice'])])
    table(out,['组','选参 1–3','选参 ΔA','验证 4','验证 5','验证 4–5 ΔA','测试 1–5 ΔA'],rows)
    paragraph('最后两次验证沿用同一批患者，仅核查独立随机种子上的变化。候选锁定后才汇总这些分数，没有再次筛选。固定四组始终保留。GPM 获得了额外保护范围比较机会，结果与原始方法分列。历史低分已知，这轮测试属于同一批病例上的事后分析。见[验证集逐 seed 结果](tables/validation_seeds.csv)。')
    if (root/'early_validation.json').is_file():
        early=as_json(root/'early_validation.json')
        assert len(early)==6 and all(z['split']=='val' for z in early)
        e={(z['setting'],z['seed']):z for z in early}
        assert set(e)=={(k,i) for k in ('F','CE') for i in (1,2,3)}
        maxgap=max(abs(v0-w0) for i in (1,2,3) for metric in ('local','foreground')
                   for v0,w0 in zip(e['F',i][metric],scores['F',i][metric]))
        paragraph('训练期间使用 CPU 单独读回已完成的前三个 seed，核对损失设置，不参与决策。下表为同一批验证患者的临时读数。F 共 18 项局部与前景分数和正式 GPU 计算的最大绝对差为 '+fmt(maxgap,6)+' 个百分点。[提前核查说明](验证集提前核查.md)　·　[六次读数](early_validation.json)')
        table(out,['CPU 验证','A-Dice','任务 1 前景','任务 2 前景','任务 3 前景'],
              [[k,pm([e[k,i]['A'] for i in (1,2,3)]),
                *[fmt(st.mean(e[k,i]['foreground'][j] for i in (1,2,3))) for j in range(3)]]
               for k in ('CE','F')])
    paragraph('## 4　旧类丢失发生在分类层还是上游')
    paragraph('用验证集旧前景检查前后两个阶段。保持八通道竞争，分别只换编码器、解码器和 BN 构成的整个上游，或只换 1×1 分类层。下表是从第二阶段到第三阶段的五个旧类，每个类别按病例等权平均，再对五类等权平均。与上面的局部 A-Dice、验证任务均值和整心测试读数分别计算。')
    scope=transitions['settings']
    tab=[]
    for k in scope:
        h=changes[k,2,3]
        tab.append([k,*[fmt(h[q]) for q in ('before','only_upstream','only_head','after')],
          *[sign(h[q]) for q in ('change','upstream','head','interaction')]])
    table(out,['组','换前','只换上游','只换分类层','都替换','总变化','上游分量','分类层分量','交互项'],tab)
    z=changes['A',2,3]
    paragraph('**全部行投影时，旧类对上游替换更敏感。** A 组从第二阶段的 '+fmt(z['before'])+' 出发。只换分类层为 '+fmt(z['only_head'])+'，只换上游则降到 '+fmt(z['only_upstream'])+'。保留早期分类层不足以恢复旧类，仍需考虑上游表征和 BN 等因素。O 组在这一步的旧类总变化为 '+sign(changes['O',2,3]['change'])+' 个百分点。')
    paragraph('两种替换顺序的边际变化取均值，得到相加恰为总变化的上游和分类层分量，交互项单列衡量次序依赖。跨阶段拼接可能破坏协同关系，分量用于定位敏感性，不能作因果断言。')
    paragraph('下表记录第 2 至 3 阶段的参数变化。编码和解码卷积列为相对于第二阶段权重范数的百分比。分类行列为每行 L2 位移的组内均值。BN 两列是对应向量的 L2 位移。')
    table(out,['组','编码与桥接 %','解码 %','旧行','新行','背景行','BN 仿射','BN 统计'],
          [[k,*[fmt(100*changes[k,2,3][j],2) for j in ('encoder_relative','decoder_relative')],
            *[fmt(changes[k,2,3][j],4) for j in ('old','new','background','bn_affine','bn_buffer')]] for k in scope])
    paragraph('行位移小不保证旧前景保留。背景、新类别得分或上游表征仍能改变竞争结果。阶段 1→2 和 1→3 也在[逐次交叉检查](tables/validation_transitions.csv)中。')
    paragraph('## 5　投影检查与运行量')
    rows=[]
    for k in ORDER:
        if k=='F' or (k,1,2) not in passed:continue
        pairs_k=[(i,t) for a,i,t in passed if a==k]
        def by(t):return [passed[k,i,t] for i,v0 in pairs_k if t==v0]
        def head_rank(t):
            return fmt(st.mean(z['rank'][-1] for z in by(t)),1)+'/32' if OPTIONS[k].output in ('old','all') else '—'
        def conv_ratio(t):
            n=OPTIONS[k].features
            return fmt(100*st.mean(sum(q['rank'][:n])/sum(q['dimension'][:n]) for q in by(t)),1)
        def old_drift(t):return fmt(st.mean(st.mean(q['drift'][1:(4 if t==2 else 6)]) for q in by(t)),4)
        rows.append([k,len(by(2)),conv_ratio(2),conv_ratio(3),head_rank(2),head_rank(3),old_drift(2),old_drift(3)])
    table(out,['组','n','卷积秩比 T2 %','T3 %','分类层秩 T2','T3','旧行位移 T2','T3'],rows)
    paragraph('卷积秩比为受保护卷积层输入子空间总秩除以总输入维度。分类层只在执行投影时有秩。F 的卷积投影秩见[配对训练子空间](tables/subspaces.csv)。每个追加阶段核对首批被投影方向的梯度残余以及未投影行是否仍等于原始梯度。')
    n=len(search['trials'])
    res=max(q['probe']['feature_error'] for q in passed.values())
    head=max(q['probe']['output_error'] or 0 for q in passed.values())
    paragraph(f"数值检查中，未中心化二阶矩与直接 SVD 投影矩阵的最大绝对差为 {checks['svd_gap']:.3g}。训练首批梯度的最大相对残余在卷积为 {res:.3g}，在分类层为 {head:.3g}。每阶段 150 轮、28,200 次更新。配对重训 25 个阶段，在此基础上追加 {n} 组两阶段序列，共 {25+2*n} 个训练阶段、{(25+2*n)*28200:,} 次更新。保护范围对照实际完成 {len(keys)} 组，每组 5 个 seed，复用 F 与共同第一阶段。")
    paragraph('第一次尝试在首个参数更新前因 1×1 卷积的梯度展平视图与写回张量共享存储而退出。改为先在独立副本上投影，补做 channels-last 布局检查，再从原有首阶段权重启动。未改变掩码、阈值或训练轮数。')
    paragraph('实际四组都沿用项目的中心化表示与 0.970 初始阈值。单头分割和旧前景行的选择属于本实验适配。未中心化基、其他能量阈值和 BN 冻结候选均未训练。详见[训练核对](tables/scope_training.csv)和[各层子空间](tables/scope_subspaces.csv)。')
    (root/'GPM保护范围与选参.md').write_text('\n'.join(out).rstrip()+'\n',encoding='utf8')
    print('reconstructed',len(keys),'settings',n,'candidate sequences',len(changes),'validation transitions')
if __name__=='__main__':write_report()
