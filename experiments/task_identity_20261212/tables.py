"""Print the prespecified comparisons from validated aggregate results."""
import json
from pathlib import Path
d=Path.cwd()
results=json.loads((d/'summary.json').read_text())
names=['SGD','Online EWC','ER','DAN','CIT Organ','SAM + LoRA']
labels={'oracle':'真实任务 ID','cosine':'余弦','mahalanobis':'马氏'}
def fmt(pair):
    if pair is None:
        return '未定义'
    return f'{100*pair[0]:.2f} ± {100*pair[1]:.2f}'
def show(items):
    print('| '+' | '.join(items)+' |')
def header(items):
    show(items)
    show(['---']*len(items))
def grouped():
    for m,name in zip(['sgd','ewc_on','er','dan','cit_organ','O2'],names):
        for k,label in labels.items():
            yield name,label,results[m][k]
print('## 四阶段结束后的分割表现\n')
header(['方法','选头方式','前景 A-Dice (%)','相对真实 ID 差值 (pp)','BWT (pp)','BWTR (%)'])
for name,label,v in grouped():
    show([name,label]+[fmt(v[k]) for k in ['a_dice','delta','bwt','bwtr']])
print('\n## 任务识别与未知任务检测\n')
header(['方法','路由','最终病例准确率 (%)','最终器官等权准确率 (%)','旧任务识别率变化 (pp)','AUROC (%)','FPR95 (%)'])
for name,label,v in grouped():
    if 'auroc' in v:
        show([name,label]+[fmt(v[k]) for k in ['accuracy','macro','routing_change','auroc','fpr95']])
print('\n## 分阶段表现\n')
header(['方法','路由','阶段','任务识别准确率 (%)','器官等权准确率 (%)','A-Dice (%)','AUROC (%)','FPR95 (%)'])
for name,label,v in grouped():
    for t,row in enumerate(v.get('by_stage',[]),1):
        show([name,label,str(t)]+[fmt(row[k]) if k in row else '—' for k in ['accuracy','macro','a_dice','auroc','fpr95']])
