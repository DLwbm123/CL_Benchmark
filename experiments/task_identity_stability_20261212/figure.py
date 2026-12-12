"""Produce a vector figure and a PNG from method-level aggregates."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle
from aggregate import names,titles

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'svg.fonttype':'path',
    'axes.linewidth':0.6, 'text.color':'#17283A','axes.labelcolor':'#17283A','axes.titleweight':'bold',
    'svg.hashsalt':'organ-route-v1'})
def get(p):
    return json.loads(Path(p).read_text())

def table(ax,arr,ceiling,color):
    x0=np.array(to_rgb('#F4F7FA'))
    x1=np.array(to_rgb(color))
    ax.set(xlim=(-.5,3.5),ylim=(5.5,-.5))
    ax.set_xticks(range(4),['Updating','Fixed','Shallow','Gray'],fontsize=9.0)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=5)
    ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    for y,row in enumerate(arr):
        for x,val in enumerate(row):
            intensity=min(max(val/ceiling,0),1)
            rgb=x0*(1-intensity)+x1*intensity
            ax.add_patch(Rectangle((x-.49,y-.49),.98,.98,fc=rgb,ec='none'))
            contrast=np.dot(rgb,[.21,.72,.07])
            ax.text(x,y,f'{val:.1f}',ha='center',va='center',fontsize=10.3,
                    color='#12243A' if contrast>.57 else 'white',weight='bold' if x==1 else 'normal')

def dumbbell(ax,old,new,ref):
    ax.set(xlim=(0,82),ylim=(5.5,-.5))
    ax.set_xticks(range(0,81,20))
    ax.set_yticks([])
    ax.tick_params(axis='x',length=0,labelsize=9,colors='#5D6978')
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.vlines(np.arange(0,81,20),-.48,5.48,lw=.65,color='#D3DDE5',zorder=0)
    for y in range(6):
        if y%2==0:
            ax.axhspan(y-.49,y+.49,color='#F4F7FA',zorder=-1)
        ax.plot([old[y,0],new[y,0]],[y+.13,y-.13],lw=1.15,color='#AAB8C2',zorder=1)
        ax.plot([ref[y],ref[y]],[y-.34,y+.34],lw=1.8,color='#263749',zorder=2)
        for pair,offset,color,marker in [(old,.13,'#BB521C','o'),(new,-.13,'#006B78','D')]:
            x,sd=pair[y]
            ax.errorbar(x,y+offset,xerr=sd,color=color,marker=marker,linestyle='none',
                ms=5.4,lw=1.2,capsize=2.5,markeredgecolor='white',markeredgewidth=.5,zorder=3)
        gain=new[y,0]-old[y,0]
        ax.text(81.4,y,('0.0' if abs(gain)<.05 else f'{gain:+.1f}'),fontsize=9.0,
                color='#004F5D',weight='bold',ha='right',va='center',
                bbox=dict(boxstyle='square,pad=0.08',facecolor='white',alpha=.82,edgecolor='none'))
    ax.text(.995,1.035,'Δ (pp)',fontsize=9,transform=ax.transAxes,ha='right',va='bottom')

def main():
    root=Path('../task_identity_20261212')
    if not root.exists():root=Path('../run_20261212_routing')
    original=get(root/'summary.json')
    test=get('final/aggregate.json')
    fig=plt.figure(figsize=(14.1,8.05),facecolor='white')
    grid=fig.add_gridspec(2,3,height_ratios=[1,1],width_ratios=[1.04,1.25,1.04],
                          left=.128,right=.984,bottom=.123,top=.823,hspace=.455,wspace=.16)
    parts=[]
    for i,metric in enumerate(['cosine','mahalanobis']):
        a,b,c=[fig.add_subplot(grid[i,j]) for j in range(3)]
        parts.append((a,b,c))
        slots=[[original[m][metric],*[test[m][k+'_'+metric] for k in ('fixed','compact','input')]] for m in names]
        table(a,100*np.array([[r['macro'][0] for r in row] for row in slots]),100,'#075F72')
        table(c,100*np.array([[r['fpr95'][0] for r in row] for row in slots]),35,'#A34C25')
        dumbbell(b,100*np.array([z[0]['a_dice'] for z in slots]),100*np.array([z[1]['a_dice'] for z in slots]),
                 [100*test[m]['oracle']['a_dice'][0] for m in names])
        for y,n in enumerate(titles):
            a.text(-.67,y,n.replace('CIT Organ','CIT'),ha='right',va='center',fontsize=10.3,clip_on=False)
        a.text(-.052,1.035,['Cosine','Mahalanobis'][i],transform=a.transAxes,ha='right',va='bottom',fontsize=11.1,
               color='#15314B',weight='bold')
    for panel,ax,title in zip('ABC',parts[0],[
            'Task macro recall (%)','Foreground A-Dice (%)','OOD FPR95 (%)']):
        fig.text(ax.get_position().x0,.928,panel+'    '+title,fontsize=12.5,weight='bold',va='bottom')
    handles=[Line2D([],[],marker='o',ls='none',color='#BB521C',label='Updating features'),
             Line2D([],[],marker='D',ls='none',color='#006B78',label='Fixed features'),
             Line2D([],[],marker='|',ms=11,markeredgewidth=1.8,ls='none',color='#263749',label='Known ID')]
    fig.legend(handles=handles,bbox_to_anchor=(.568,.911),loc='upper center',frameon=False,ncol=3,
               handlelength=.9,handletextpad=.35,columnspacing=1.05,fontsize=9.2,borderaxespad=0)
    fig.text(parts[0][0].get_position().x0,.894,'Final stage, higher is better',fontsize=9.3,color='#526577')
    fig.text(parts[0][2].get_position().x0,.894,'Stages 1–3, lower is better',fontsize=9.3,color='#526577')
    fig.add_artist(Line2D([.026,.983],[.48,.48],lw=.7,color='#DAE1E9',transform=fig.transFigure))
    fig.text(.028,.047,'Dots and whiskers show mean ± SD over five seeds.  Δ = fixed minus updating.  The two rows use the same segmentation weights.',fontsize=10.2)
    fig.text(.028,.019,'Fixed uses the first encoder. Shallow uses its first layer. Gray uses pooled image intensity. FPR95 color saturates at 35%.',fontsize=9.7,color='#526577')
    for ext in ['svg','png']:
        fig.savefig('routing.'+ext,dpi=190,metadata={'Date':None} if ext=='svg' else {})
    svg = Path('routing.svg')
    svg.write_text(''.join(line.rstrip() + '\n' for line in svg.read_text().splitlines()))
    plt.close(fig)

if __name__=='__main__':main()
