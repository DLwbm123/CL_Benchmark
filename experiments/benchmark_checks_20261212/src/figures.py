"""Diagnostic charts. All inputs are the anonymous numeric summaries."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
from tables import data, exists, Path
out=Path('figures')
out.mkdir(exist_ok=True)
ink='#162f46'; subtle='#4a6579'; blue='#2464ac';green='#007c70';amber='#ba541c';gray='#99afbf'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':ink,'axes.labelcolor':subtle,
                     'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#cfdae1',
                     'xtick.color':subtle,'ytick.color':subtle,'xtick.major.size':0,'ytick.major.size':0})
def layout(title,subtitle,h=5.15,ratios=(1,1),left=.075,space=.27):
    f,axes=plt.subplots(1,len(ratios),gridspec_kw=dict(width_ratios=ratios),figsize=(11.4,h))
    f.subplots_adjust(top=.735,bottom=.205,left=left,right=.965,wspace=space)
    f.text(.042,.912,title,size=17,weight='bold')
    f.text(.043,.845,subtitle,color=subtle,size=10.3)
    return f,axes
def panel(a,title,which='y'):
    a.set_title(title,loc='left',pad=12,size=11.3)
    a.grid(axis=which,color='#e3ebee',lw=.8);a.set_axisbelow(True)
def finish(f,n,line):
    f.text(.043,.046,line,size=9.2,color=subtle)
    f.savefig(out/(n+'.png'),dpi=160,facecolor='white')
    plt.close(f)
def medical():
    z=data('medical')['channels']['micro']
    mats=data('medical_matrices')['rows']
    f,(a,b)=layout('Six-site prostate test  /  acquisition and retention',
                   'Locked author-network snapshots     •     31 patients     •     5 paired seeds     •     Equal weight for each site',ratios=(1.15,1))
    panel(a,'A    Foreground Dice at the final stage')
    labels=['BIDMC','HK','ISBI','UCL','ISBI 1.5','I2CVB']
    for method,col,dx,name in [('ted',blue,-.07,'TED'),('cauaug',green,.07,'CauAug')]:
        x=np.arange(6)+dx
        values=np.array([r['channels']['micro']['matrix'][-1] for r in mats if r['method']==method])
        a.vlines(x,values.min(0),values.max(0),lw=2,color=col,alpha=.32)
        a.scatter(x,values.mean(0),s=42,color=col,zorder=3,label=name)
    a.set_xticks(range(6),labels,fontsize=9)
    a.set_ylabel('Dice (%)');a.set_xlim(-.52,5.52)
    a.set_ylim(bottom=min(35,a.get_ylim()[0]),top=100)
    a.legend(frameon=False,ncol=2,loc='upper left',handletextpad=.25,borderaxespad=.12)
    panel(b,'B    Paired difference, CauAug minus TED','x')
    b.axvline(0,c=gray,lw=1.1)
    fields=['initial_skill','old','A','BWT']
    for y,k in enumerate(fields):
        v=z[k]['pairs']['cauaug-ted']
        lo,hi=v['crossed_95'];m=v['mean'];c=green if m>=0 else blue
        b.plot([lo,hi],[y,y],c=c,lw=2.5,solid_capstyle='round')
        b.scatter([m],[y],marker='o',edgecolors='white',c=c,s=53,zorder=3)
        b.text(m,y-.20,f'{m:+.2f}',color=c,ha='center',weight='bold',size=9)
    b.set_xlim(-6.2,20);b.set_ylim(3.5,-.66)
    b.set_xlabel('Difference (percentage points)',labelpad=9)
    b.set_yticks(range(4),['At acquisition','Final, sites 1–5','Final, all sites','BWT'])
    finish(f,'medical','A shows means and the range across seeds. B shows paired means with 95% intervals from 20,000 crossed seed and within-site patient resamples.')
def heart():
    z=data('anomaly')
    labels=['All background','DAN, current path','DAN, matched heads','ER, standard','ER, ml variant','SGD','Joint, archived','MiB']
    groups=[None]+[z['per_path'][k] for k in ['dan_regular','dan_matched','er_regular','er_ml','sgd_regular','joint_regular','mib_regular']]
    if exists('repaired'):
        groups.append(data('repaired')['heart']);labels.append('LwF, corrected run')
    f,(a,b)=layout('Whole-heart diagnostics  /  scoring changes the interpretation',
               '9 test volumes     •     7 foreground structures     •     5 seeds per model     •     Archived paths and numerical checks',5.95,(1.06,1),.195,.20)
    panel(a,'A    Slice score vs volume foreground','x')
    panel(b,'B    Foreground by acquisition group','x')
    for ax,fields,colors,titles in [
        (a,['legacy','foreground'],[amber,blue],['WCD','Foreground']),
        (b,['old5','new2'],[subtle,green],['First 5','Last 2'])]:
        xs=np.array([[u[k]['mean'] if u is not None else (z['control']['legacy']*100 if k=='legacy' else 0) for k in fields] for u in groups])
        y=np.arange(len(xs))
        ax.hlines(y,xs.min(1),xs.max(1),color='#cbd6df',lw=2)
        for j in (0,1):
            ax.scatter(xs[:,j],y,c=colors[j],marker='o' if j else 's',s=42,edgecolors='white',lw=.7,label=titles[j],zorder=3)
        ax.set_yticks(y,labels if ax is a else ['']*len(y))
        ax.set_ylim(len(y)-.45,-.62);ax.set_xlim(-3,84);ax.set_xticks([0,20,40,60,80])
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.058),frameon=False,ncol=2,handletextpad=.25)
    finish(f,'diagnostic','Scores in %. WCD averages slices and classes including background and empty matches. Volume Dice averages the foreground structures and patients.')
def split_check():
    z=data('splits')['checks']
    names=['sgd','er','er_ml','mib','rma','joint','dan']
    labels=['SGD','ER','ER, ml variant','MiB','Reference','Joint','DAN']
    f,(a,b)=layout('Class-CL  /  tracing the historical local-label scores',
                   'Seven archived configurations     •     5 training seeds each     •     The same snapshots evaluated on both splits',5.75,(1.2,1),.145,.32)
    panel(a,'A    Largest gap from the log, by seed','x')
    panel(b,'B    Mean final A-Dice','x')
    a.axvline(.1,color=ink,lw=1,ls='--',zorder=1)
    a.text(.1,-.76,'0.1',ha='center',va='center',color=ink,weight='bold',size=9,bbox=dict(fc='white',ec='none',pad=.8))
    for i,m in enumerate(names):
        q=z[m];check=q['check'];y=i+np.linspace(-.2,.2,5)
        for col,key,marker,text in [(amber,'val','o','Validation'),(blue,'test','s','Test')]:
            a.scatter(check['max_'+key+'_gap'],y,c=col,marker=marker,label=text if i==0 else None,
                      s=20,alpha=.88,edgecolors='white',lw=.35,zorder=2)
        if m=='rma':continue
        vals=[q[part]['A']['mean'] for part in ('val','test')]
        ypts=[i-.10,i+.10]
        b.plot(vals,ypts,color=gray,lw=1.4)
        for x,yp,c,marker in zip(vals,ypts,[amber,blue],['o','s']):b.scatter(x,yp,c=c,s=42,marker=marker,edgecolors='white',lw=.65,zorder=3)
        b.text(max(vals)+1.8,i,f'{vals[1]-vals[0]:+.2f}',fontsize=9.2,ha='left',va='center',color=subtle)
    a.set_xscale('log');a.set_xlim(.0004,70)
    a.set_xticks([.001,.01,.1,1,10],['0.001','0.01','0.1','1','10']);a.minorticks_off()
    b.set_xlim(32,92);b.set_xticks([40,50,60,70,80,90])
    for ax in (a,b):
        ax.set_ylim(6.65,-1.02)
        if ax is a:ax.set_yticks(range(7),labels)
        else:ax.set_yticks([0,1,2,3,5,6],labels[:4]+labels[5:])
    a.legend(ncol=2,handletextpad=.2,loc='upper center',frameon=False,bbox_to_anchor=(.5,-.055))
    b.set_xlabel('A-Dice (%)',labelpad=9)
    finish(f,'class_split','A uses the maximum absolute difference over six seen-task cells (points, log scale). B labels show test minus validation in points.')
def paired_change():
    q=data('ordering')['channels']['legacy']['by_order']
    f,(a,b)=layout('Changing the order  /  five paired training seeds',
                   'Each row connects the same seed in two retrained sequences. Positive differences favor the first method.',5.2,(1,1),.092,.21)
    for ax,key,label in [(a,'er-sgd','A    ER minus SGD'),(b,'ewc-sgd','B    Online EWC minus SGD')]:
        panel(ax,label,'x')
        x,y=[np.asarray(q[k]['A']['pairs'][key]['values']) for k in ('reverse','alternate')]
        ax.axvline(0,color=ink,lw=1.05,ls='--',zorder=1)
        for i,(v,w) in enumerate(zip(x,y)):
            ax.plot([v,w],[i-.045,i+.045],lw=1.9,color=gray,zorder=2)
        for vals,offset,c,marker,text in [(x,-.045,blue,'o','654321'),(y,.045,amber,'D','356412')]:
            ax.scatter(vals,np.arange(5)+offset,color=c,edgecolors='white',marker=marker,s=60,lw=.85,label=text,zorder=3)
        ax.set_yticks(range(5),['Seed '+str(i) for i in range(1,6)])
        ax.set_ylim(4.52,-.60);ax.margins(x=.08)
        ax.xaxis.set_major_locator(mtick.MaxNLocator(nbins=6))
        ax.legend(frameon=False,ncol=2,bbox_to_anchor=(.5,-.065),loc='upper center',handletextpad=.2)
    finish(f,'rank_change','Final A-Dice differences in percentage points. The vertical line marks a tie. Several small differences in panel B are close to zero.')
def ordering():
    results=data('ordering')
    src=results['selection']['source']
    channel=results['channels']['legacy']
    names=['default','reverse','alternate'];labels=['123456','654321','356412']
    if src!='fresh':labels[0]+='*'
    f,(a,b)=layout('Task order  /  paired six-site retraining',
                   'Three fixed permutations     •     5 paired seeds per method     •     Test scores include background     •     Equal site weights',5.3)
    methods=['sgd','ewc','er'];colors=[subtle,blue,green]
    for ax,metric,title in [(a,'A','A    Final A-Dice (%)'),(b,'BWT','B    BWT (percentage points)')]:
        panel(ax,title)
        for j,(m,c,n) in enumerate(zip(methods,colors,['SGD','Online EWC','ER'])):
            x=np.arange(3)+.148*(j-1)
            z=[channel['by_order'][k][metric]['arms'][m] for k in names]
            y=[v['mean'] for v in z]
            for u,v in zip(x,z):
                ax.vlines(u,*v['crossed_95'],color=c,lw=2.1,alpha=.64)
            ax.scatter(x,y,color=c,edgecolor='white',s=58,zorder=3,label=n)
        ax.set_xticks(range(3),labels)
        ax.set_xlim(-.44,2.44)
        ax.yaxis.set_major_locator(mtick.MaxNLocator(nbins=6))
        ax.legend(frameon=False,ncol=3,bbox_to_anchor=(.5,-.065),loc='upper center',handletextpad=.2)
    note='Means and 95% crossed resampling intervals. '
    note+=('All 45 sequences use the same training implementation.' if src=='fresh' else '* Default uses archived weights. Only the other two orders share the new execution path.')
    finish(f,'ordering',note)
if __name__=='__main__':
    medical();heart()
    if exists('splits'):split_check()
    if exists('ordering'):ordering();paired_change()
