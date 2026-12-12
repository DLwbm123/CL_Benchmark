"""Produce paired summaries. Raw scores stay on a [0,1] scale until rendering."""
from pathlib import Path
import json
import statistics as st
from aggregate import names,titles,load,pair,save
from itertools import product

def get(path):
    return json.loads(Path(path).read_text())
def show(v,scale=100,n=2):
    if v[0] is None:return '未定义'
    return f'{scale*v[0]:.{n}f} ± {scale*v[1]:.{n}f}'
def join(vals):
    return '| '+' | '.join(map(str,vals))+' |'
def table(cols,rows):
    return '\n'.join([join(cols),join(['---']*len(cols)),*map(join,rows)])
def same(a,b):
    return abs(a-b)<1.e-9

def run():
    # For public reruns, the first experiment is a sibling directory.
    original=Path('../task_identity_20261212')
    if not original.exists():original=Path('../run_20261212_routing')
    prior=get(original/'summary.json')
    final=get('final/aggregate.json')
    moving=get('valid/aggregate.json')
    light=get('compact/aggregate.json')
    choice=get('decision.json')
    assert choice['locked'] and choice['metric']=='cosine'
    key=choice['primary']+'_cosine'
    baseline='cosine'
    verification=[];delta_rows=[];profile_rows=[];ood_rows=[];control_rows=[];validation=[];primary_rows=[]
    separate=[];errors=[];series=[];stats={};detector=[];task_rows=[];cases=0
    raw_reference={}
    for j,(m,title) in enumerate(zip(names,titles)):
        old=[load(original,j,i) for i in range(1,6)]
        now=[load('final',j,i) for i in range(1,6)]
        new=final[m]
        oracle=new['oracle']; k=new[key]
        for a,b in zip(old,now):
            assert (a['method'],a['seed'])==(b['method'],b['seed'])
            assert b['direct']['primary']==key
            cases+=b['direct']['scored_cases']
            for t,(r0,r1) in enumerate(zip(a['stages'],b['stages'])):
                assert max(abs(x-y) for x,y in zip(r0['oracle']['dice'],r1['oracle']['dice']))<=.001
                for metric in ('cosine','mahalanobis'):
                    tag=(metric,t)
                    cm=r1['input_'+metric]['confusion']
                    assert raw_reference.setdefault(tag,cm)==cm
                assert abs(r1[key]['a_dice']-st.mean(r1['direct_dice']))<=.001
        errors.extend(z['direct']['max_score_error'] for z in now)
        verification.extend(z['direct']['max_reference_error'] for z in now)
        paired=[b['summary'][key]['a_dice']-a['summary'][baseline]['a_dice'] for a,b in zip(old,now)]
        gains=pair(paired)
        signs=[sum(x>1.e-8 for x in paired),sum(abs(x)<=1.e-8 for x in paired),sum(x< -1.e-8 for x in paired)]
        prev=prior[m][baseline]
        primary_rows.append([title,show(oracle['a_dice']),show(prev['a_dice']),show(k['a_dice']),
                             show(gains),show(k['delta']),'/'.join(map(str,signs))])
        delta_rows.append([title,show(prev['macro']),show(k['macro']),show(prev['bwt']),show(k['bwt']),
                           show(k['bwtr']),show(k['routing_change'])])
        det={}
        for kind in ('cosine','mahalanobis'):
            comp=new['fixed_'+kind]; prevd=prior[m][kind]
            diff={name:pair(y['summary']['fixed_'+kind][name]-x['summary'][kind][name] for x,y in zip(old,now))
                  for name in ('auroc','fpr95','macro','a_dice')}
            det[kind]=diff
            detector.append([title,'余弦' if kind=='cosine' else '马氏',show(prevd['auroc']),show(comp['auroc']),
                             show(diff['auroc']),show(prevd['fpr95']),show(comp['fpr95']),show(diff['fpr95'])])
        for identifier,label in [('fixed','首阶段完整特征'),('compact','浅层'),('input','灰度')]:
            for metric,distance in [('cosine','余弦'),('mahalanobis','马氏')]:
                z=new[identifier+'_'+metric]
                control_rows.append([title,label,distance,show(z['a_dice']),show(z['delta']),show(z['macro']),
                                    show(z['accuracy']),show(z['bwt']),show(z['bwtr']),show(z['auroc']),show(z['fpr95'])])
                for t,row in enumerate(z['stages'],1):
                    series.append([title,label,distance,t,show(row['a_dice']),show(row['macro']),show(row['accuracy']),
                                 show(row['auroc']) if t<4 else '—',show(row['fpr95']) if t<4 else '—'])
        for organ in range(4):
            last=k['stages'][-1]
            task_rows.append([title,['左房','前列腺','肝脏','脑肿瘤'][organ],
                              show(last['per_task_recall'][organ]),show(last['per_task_dice'][organ]),
                              show(oracle['stages'][-1]['per_task_dice'][organ])])
        md=moving[m]['moving_cosine']['stages'][-1]
        fd=moving[m]['fixed_cosine']['stages'][-1]
        validation.append([title,show(md['old_drift'],1,4),show(md['old_margin'],1,4),show(fd['old_margin'],1,4),
                           show(md['macro']),show(fd['macro']),show(light[m]['compact_cosine']['macro']),
                           show(light[m]['input_cosine']['macro'])])
        for kind in ('moving','fixed','compact','input'):
            q=(moving if kind in ('moving','fixed') else light)[m][kind+'_cosine']
            separate.append([title,kind,f"{100*q['worst_macro']:.2f}",f"{100*q['max_gap']:.2f}",'通过' if q['passes'] else '未通过'])
        time={unit:{route:pair(r['latency'][unit][route] for r in now) for route in ('oracle','fixed','compact','input')}
              for unit in ('ms_per_slice','ms_per_case')}
        memory=new['memory']
        timing=time['ms_per_slice']
        profile_rows.append([title,*[show(timing[k],1,3) for k in ('oracle','fixed','compact','input')],
                             memory['first_weights_extra_bytes'],memory['early_extra_bytes']])
        stats[m]=dict(delta_vs_moving=gains,signs=signs,paired=paired,
                      stationary_minus_moving=det,latency=time,extra_state=memory)
    assert cases==2880
    save('paired.json',dict(primary=key,observations=cases,max_aggregate_error=max(errors),
         max_reference_error=max(verification),methods=stats))
    parts=['# 选头与未知任务检测的完整比较',
           '百分数或百分点，另注除外。五个固定训练 seed 的均值 ± 样本标准差。配对差先逐 seed 计算，再取均值。每个 seed 重用相同病例。初始实验中的 O2 对应无框 SAM + LoRA。当前特征指分割网络随增量阶段更新，DAN 固定第一分支。固定特征指选头时始终使用首阶段特征。每个阶段的分割器及输出头本身保持原配置。',
           '## 测试集主结果',
           '改进为锁定方案减当前特征余弦，剩余差值为锁定方案减已知 ID。方向按五个 seed 的正、零、负变化计数，数值误差容限为 1e−8。',
           table(['模型','已知 ID A-Dice','当前特征余弦','固定特征余弦','改进 (pp)','剩余差值 (pp)','正/零/负'],primary_rows),
           table(['模型','原宏召回','固定后宏召回','原 BWT (pp)','固定后 BWT (pp)','固定后 BWTR (%)','旧任务识别变化 (pp)'],delta_rows),
           '## 旧任务的特征失配（验证集）',
           '余弦漂移为同一验证病例初见描述子与末阶段描述子的余弦距离。间隔为最接近的错误中心距离减正确中心距离，正数表示正确中心更近。两者先按旧器官等权再跨 seed 汇总。后四列是末阶段全部器官的宏召回，均用余弦路由。',
           table(['模型','旧任务漂移','当前间隔','固定间隔','当前','固定','浅层','灰度'],validation),
           '### 验证集预定规则',
           '取阶段 2–4 中最小的五 seed 平均宏召回与最大的平均分割损失。锁定只考虑模型内余弦候选。灰度用于检查图像来源与解剖的可分性。',
           table(['模型','表示','最低宏召回 (%)','最大损失 (pp)','验收'],separate),
           '## 未见器官检测（测试集）',
           '阶段 1–3 等权。差值为固定首阶段减原动态表示，单位百分点。AUROC 越高越好，FPR95 越低越好。OOD 为正类。阶段 4 不计算 OOD。',
           table(['模型','距离','原 AUROC','固定 AUROC','差值','原 FPR95','固定 FPR95','差值'],detector),
           '## 统计量与时延',
           '每个单元格为每张切片毫秒数。预热后在 GPU 上对同一组四个验证病例同步计时，配置轮换，三次中位数后跨五个 seed 汇总。非独占时延仅供参考。末两列是单独保留的可变权重及缓冲区字节数，未含共同的 8,192 字节余弦原型。详细定义见 [复核说明](复核说明.md)。',
           table(['模型','已知 ID','固定','浅层','灰度','固定额外权重 (B)','浅层额外权重 (B)'],profile_rows),
           '## 各器官末阶段表现（测试集）',
           table(['模型','器官','固定特征召回','固定特征 Dice','已知 ID Dice'],task_rows),
           '## 各对照完整结果（测试集）',
           table(['模型','表示','距离','A-Dice','相对已知 ID (pp)','宏召回','病例准确率','BWT (pp)','BWTR (%)','AUROC','FPR95'],control_rows),
           '## 逐阶段指标（测试集）',
           table(['模型','表示','距离','阶段','A-Dice','宏召回','病例准确率','AUROC','FPR95'],series)]
    Path('分项表.md').write_text('\n\n'.join(parts)+'\n')
    print('Scored stage-case occurrences',cases,'largest score discrepancy',max(errors),'archive discrepancy',max(verification))
if __name__=='__main__':run()
