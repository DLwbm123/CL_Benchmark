"""Validation evidence. Matrices are row-normalized before averaging seeds."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import to_rgb
import numpy as np
from aggregate import names,titles,load

def matrix(ax,counts,title):
    ax.set(xlim=(0,4),ylim=(4,0),aspect='equal')
    ax.set_xticks(np.arange(4)+.5,['LA','P','L','B'],fontsize=9)
    ax.set_yticks(np.arange(4)+.5,['LA','P','L','B'],fontsize=9)
    ax.tick_params(length=0,pad=4)
    ax.set_title(title,weight='bold',fontsize=11,pad=9)
    ax.set_ylabel('True task',fontsize=9)
    ax.set_xlabel('Selected head',fontsize=9)
    for spine in ax.spines.values():spine.set_visible(False)
    for row in range(4):
        for col in range(4):
            v=counts[row,col]
            fg=np.array(to_rgb('#006570' if row==col else '#AC4818'))
            bg=np.array(to_rgb('#EFF3F5'))
            ax.add_patch(Rectangle((col+.014,row+.014),.972,.972,fc=fg*v+bg*(1-v)))
            ax.text(col+.5,row+.5,f'{100*v:.0f}',ha='center',va='center',fontsize=10.3,
                    color='white' if v>.62 else '#244052',weight='bold' if v>.0 else 'normal')

def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'path','svg.hashsalt':'drift-check',
                          'text.color':'#1B3246','axes.labelcolor':'#1B3246','axes.titlecolor':'#1B3246',
                          'xtick.color':'#364D60','ytick.color':'#364D60'})
    score=json.loads(Path('valid/aggregate.json').read_text())
    fig=plt.figure(figsize=(13,4.6),facecolor='white')
    ax=fig.add_axes([.117,.244,.388,.52])
    ax.set(xlim=(-.5,2.5),ylim=(5.5,-.5))
    ax.set_xticks([0,1,2],['Drift','Updating\nmargin','Fixed\nmargin'],fontsize=9.5)
    ax.xaxis.tick_top()
    ax.set_yticks(range(6),titles,fontsize=10)
    ax.tick_params(length=0,pad=6)
    for sp in ax.spines.values():sp.set_visible(False)
    for i,m in enumerate(names):
        a=score[m]['moving_cosine']['stages'][-1]
        b=score[m]['fixed_cosine']['stages'][-1]
        for j,values in enumerate([a['old_drift'],a['old_margin'],b['old_margin']]):
            v,sd=values
            if abs(v)<.00005:v=0
            color='#F2F5F7' if j==0 else ('#FBE8DE' if v<0 else '#D5EFEF')
            ax.add_patch(Rectangle((j-.49,i-.475),.98,.95,fc=color))
            ax.text(j,i,f'{v:.3f} ± {sd:.3f}',ha='center',va='center',fontsize=9.2,color='#233E55' if j==0 else ('#922E05' if v<0 else '#064F55'))
    fig.text(.027,.912,'A    Old-task features at stage 4',fontsize=12.5,weight='bold')
    fig.text(.55,.912,'B    Head selection for CIT by true task (%)',fontsize=12.5,weight='bold')
    for j,(name,title) in enumerate([('moving_cosine','Updating encoder'),('fixed_cosine','First encoder')]):
        rows=[]
        for seed in range(1,6):
            cm=np.asarray(load('valid',4,seed)['stages'][-1][name]['confusion'],dtype=float)
            rows.append(cm/cm.sum(axis=1,keepdims=True))
        matrix(fig.add_axes([.557+j*.224,.254,.19,.49]),np.mean(rows,axis=0),title)
    fig.text(.027,.084,'Validation over five seeds. Drift is the cosine distance from the same case at task arrival. A positive margin favors the correct prototype.',fontsize=9.7)
    fig.text(.027,.035,'LA = left atrium (5 cases), P = prostate (2), L = liver (4), B = brain tumor (20). Each row sums to 100%.',fontsize=9.4,color='#425D71')
    fig.savefig('validation.svg',metadata={'Date':None})
    fig.savefig('validation.png',dpi=160)
    svg = Path('validation.svg')
    svg.write_text(''.join(line.rstrip() + '\n' for line in svg.read_text().splitlines()))
    plt.close(fig)
if __name__=='__main__':main()
