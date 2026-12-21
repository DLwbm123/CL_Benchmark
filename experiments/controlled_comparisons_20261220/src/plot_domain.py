"""Site-wise scores at acquisition and the last two stages. No patient records."""
import csv, os
from pathlib import Path
from statistics import mean,stdev
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MultipleLocator
root=Path(__file__).resolve().parents[1]/'results/domain'
with (root/'by_site.csv').open() as f:rows=list(csv.DictReader(f))
sites=['BIDMC','HK','ISBI','UCL','ISBI_1.5']
mpl.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.linewidth':.8,'pdf.fonttype':42,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#333333','ytick.direction':'out',
 'axes.titleweight':'medium','text.color':'#202020','axes.labelcolor':'#202020'})
fig,axes=plt.subplots(1,2,figsize=(9.4,3.55),sharey=True)
for ax,m in zip(axes,['TED','CauAug']):
    sub=[x for x in rows if x['backbone']=='ResUNet' and x['method']==m]
    ax.grid(axis='y',lw=.55,color='#dedede')
    ax.set_axisbelow(True)
    for offset,key,tag,color,mark in [(-.21,'acquisition','At acquisition','#26709B','o'),(0,'before_last','After site 5','#4F8362','s'),(.21,'final','After site 6','#B54B34','^')]:
        points=[[float(x[key]) for x in sub if x['site']==site] for site in sites]
        assert all(len(p)==5 for p in points)
        ax.errorbar([i+offset for i in range(5)],[mean(v) for v in points],yerr=[stdev(v)for v in points],
                    color=color,marker=mark,linestyle='none',ms=5.4,elinewidth=1.15,capthick=1.15,capsize=2.7,label=tag)
    ax.set_xlim(-.52,4.52)
    ax.set_ylim(0,97)
    ax.set_yticks(range(0,91,15))
    ax.set_xticks(range(5),['BIDMC','HK','ISBI','UCL','ISBI 1.5T'])
    ax.set_title(m,fontsize=12,pad=5)
axes[0].set_ylabel("Foreground Dice (%)")
fig.subplots_adjust(left=.069,right=.986,bottom=.13,top=.772,wspace=.07)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='upper center',fontsize=10,frameon=False,handletextpad=.25,columnspacing=2.1)
for fmt in ['pdf','png']:fig.savefig(root/('retention.'+fmt),bbox_inches='tight',pad_inches=.07,dpi=165)
