"""Descriptive checks only. No configuration is selected from these aggregates."""
import json
from pathlib import Path
import statistics as st
from aggregate import names,titles,load,pair,save
from report import show,table

def main():
    original=Path('../task_identity_20261212')
    if not original.exists():original=Path('../run_20261212_routing')
    fwt=[];old=[];detail=[];all_values={}
    organs=['左房','前列腺','肝脏','脑肿瘤']
    def averaged(x):
        return st.mean(x['dice'][:3])
    for j,m in enumerate(names):
        runs=[load(original,j,i) for i in range(1,6)]
        now=[load('final',j,i) for i in range(1,6)]
        adv={}
        for root,label,key in [(runs,'当前','cosine'),(now,'固定','fixed_cosine'),(now,'灰度','input_cosine')]:
            scores=[];per={}
            for z in root:
                stages=z['stages'][:3]
                pooled=st.mean(s[key]['ood']['auroc'] for s in stages)
                equal=st.mean(st.mean(w['auroc'] for w in s[key]['future']) for s in stages)
                assert abs(z['summary'][key]['auroc']-pooled)<1e-10
                scores.append([pooled,equal,equal-pooled])
                for t,row in enumerate(stages):
                    for k,future in enumerate(row[key]['future'],t+1):
                        per.setdefault((t+1,k),[]).append(future['auroc'])
            summary=[pair(y) for y in zip(*scores)]
            adv[key]=dict(stage_mean=summary[0],equal_future_mean=summary[1],paired_change=summary[2],
                          per_future={f'{t}-{k+1}':pair(v) for (t,k),v in per.items()})
            fwt.append([titles[j],label,*map(show,summary)])
            detail.append([titles[j],label,*[show(pair(v)) for v in per.values()]])
        known=[];dynamic=[];stationary=[];retained=[]
        for src,test in zip(runs,now):
            before=src['stages'][-1]
            after=test['stages'][-1]
            known.append(averaged(after['oracle']))
            dynamic.append(averaged(before['cosine']))
            stationary.append(averaged(after['fixed_cosine']))
            retained.append(st.mean(test['stages'][t]['oracle']['dice'][t] for t in range(3)))
        restored=[u-v for u,v in zip(stationary,dynamic)]
        model_change=[u-v for u,v in zip(known,retained)]
        old.append([titles[j],*[show(pair(col)) for col in [retained,known,dynamic,stationary,restored,model_change]]])
        all_values[m]=dict(future_detection=adv,old_three_recovered=pair(restored),known_id_change=pair(model_change))
    save('diagnostics.json',all_values)
    parts=['# 旧器官遗忘与未来任务构成的敏感性分析',
           '以下均为完成方案锁定之后的描述性统计，未用于修改模型或选择距离。数值是五个训练 seed 的均值 ± 样本标准差。灰度路由确定且与训练 seed 无关，重复值不能计为五组独立的识别证据。',
           '## 排除最新任务后的分割表现',
           '表内只含左房、前列腺和肝脏，按器官等权。前四项为前景 Dice 百分数。初见使用各器官刚刚学完时的真实任务 ID 对照。识别恢复为固定特征减当前特征，单位百分点。旧分割变化为末阶段真实 ID 减初见真实 ID，等于真实 ID 下的 BWT。当前与固定均用余弦距离。改善选头无法恢复真实 ID 下已经丢失的能力。',
           table(['方法','初见真实 ID','最终真实 ID','最终当前特征','最终固定特征','识别恢复 (pp)','旧分割变化 (pp)'],old),
           '## OOD 的病例构成',
           '原主指标把每个阶段所有未见病例合并为 OOD 正类，ID 为当时已见的全部病例，先算 AUROC 再对三个阶段等权。敏感性分析将同一阶段各个未来器官的 AUROC 等权后再跨阶段平均，ID 及模型完全相同。该项仅检验未见病例构成的影响，不解决器官与来源混杂。',
           table(['方法','余弦特征','原 AUROC (%)','未来器官等权 (%)','配对差 (pp)'],fwt),
           '## 每个阶段与未见器官的配对 AUROC (%)',
           '列名为已学阶段数与该次检测中的未见器官。阶段 1 有 10 个 ID 病例，阶段 2 有 14 个，阶段 3 有 21 个。各列的 OOD 患者数依次为 4、7、30、7、30、30。前列腺仅四例，结果不宜外推。',
           table(['方法','余弦特征','1 前列腺','1 肝脏','1 脑肿瘤','2 肝脏','2 脑肿瘤','3 脑肿瘤'],detail)]
    Path('敏感性分析.md').write_text('\n\n'.join(parts)+'\n')
if __name__=='__main__':main()
