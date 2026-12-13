"""Display all prespecified scopes and validation-locked choices, including negative results."""
from statistics import mean
from html import escape
def draw(root,values,keys,paired,best,original):
    names={'E':'Encoder + bridge','F':'All 19 feature layers','A':'F + all output rows','O':'F + old rows only',
           'B':'F + fixed BN affine','R':'Uncentered basis','RB':'R + fixed BN affine',
           'RBO':'RB + old rows','RBA':'RB + all rows','L':'F + frozen old rows'}
    ink='#132F45';grey='#516A7A';muted='#D7E3E8'
    colors=['#205A9D','#087863','#B5501C']
    n=len(keys);q=len(paired);sw=1140
    section=160+n*58
    y0=section+112
    h=y0+q*41+100
    xml=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {sw} {h}" width="{sw}" height="{h}" role="img" aria-labelledby="title desc">',
         '<title id="title">GPM protection scope in class-incremental segmentation</title>',
         '<desc id="desc">Five paired seeds per setting. Local A-Dice includes background. Old and new volume Dice use all eight competing channels. The second panel shows sensitivity to seed and patient resampling.</desc>',
         '<g font-family="Arial, Helvetica, sans-serif">']
    def rect(x,y,w,h,c,rad=0):xml.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rad}" fill="{c}"/>')
    def text(x,y,t,size=14,c=ink,bold=False,anchor='start'):
        xml.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{c}">{escape(str(t))}</text>')
    def circle(x,y,r,c,stroke='none'):
        xml.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{c}" stroke="{stroke}" stroke-width="1.2"/>')
    def ln(x1,y1,x2,y2,c,w=1,dash=None):
        d=f' stroke-dasharray="{dash}"' if dash else ''
        xml.append(f'<line x1="{x1:.2f}" x2="{x2:.2f}" y1="{y1:.2f}" y2="{y2:.2f}" stroke="{c}" stroke-width="{w}"{d}/>')
    rect(0,0,sw,h,'white')
    text(28,37,'Which layers should GPM protect?',26,ink,True)
    text(28,64,'MMWHS CT   /   5 matched training seeds   /   9 test patients   /   Unbiased cross-entropy from task 2',16,grey)
    text(28,105,'Protection setting',15,ink,True)
    starts=[262,550,838]
    metrics=['A-Dice','old','new']
    for j,title in enumerate(('Local A-Dice','First five structures','Last two structures')):
        x=starts[j]
        text(x,105,title,16,colors[j],True)
        text(x+258,105,'Mean',13,grey,False,'end')
        for r in (0,25,50,75,100):
            x1=x+1.91*r
            text(x1,129,str(r),12,grey,False,'middle')
            ln(x1,136,x1,section-24,muted)
        ref=x+1.91*mean(values['F'][metrics[j]])
        ln(ref,136,ref,section-24,colors[j],1.5,'4 4')
    for i,k in enumerate(keys):
        y=161+i*58
        rect(26,y-17,46,29,'#e2f0f0' if best==k else '#f0f4f6',5)
        text(49,y+3,k,13,ink,True,'middle')
        text(80,y+1,names.get(k,'F, threshold 0.'+k[1:]),15,ink,True)
        tagline=' / '.join(t for yes,t in ((k==original,'original guard choice'),(k==best,'highest validation mean')) if yes)
        if not tagline:tagline='fixed comparison'
        text(80,y+18,tagline,12,grey)
        for j,m in enumerate(metrics):
            x=starts[j];mu=mean(values[k][m])
            xs=[x+1.91*z for z in values[k][m]]
            ln(min(xs),y,max(xs),y,colors[j],2)
            for ix,b in enumerate(xs):circle(b,y+(ix-2)*4,3.5,'white',colors[j])
            rect(x+1.91*mu-2,y-12,4,24,colors[j],1)
            text(x+258,y+5,f'{mu:.2f}',16,ink,True,'end')
        ln(26,y+31,1110,y+31,muted)
    text(27,section+12,'Open circles show the five seeds. Solid ticks show means. Each dashed line marks the corresponding mean for F.',14,grey)
    text(27,section+54,'Paired differences in local A-Dice',20,ink,True)
    x0=287;x1=807
    lo=min([0]+[v['A-Dice']['crossed'][0] for v in paired.values()])
    hi=max([0]+[v['A-Dice']['crossed'][1] for v in paired.values()])
    import math
    scale=max(1.,(hi-lo)/4.5)
    step=next(j for j in (1,2,5,10,15,20,25,40,50,75,100) if j>=scale)
    lo=math.floor(lo/step)*step;hi=math.ceil(hi/step)*step
    if lo==hi:lo-=step;hi+=step
    def xx(z):return x0+(z-lo)/(hi-lo)*(x1-x0)
    for p in range(lo,hi+1,step):
        text(xx(p),section+84,str(p),13,grey,False,'middle')
        ln(xx(p),section+91,xx(p),y0+41*q-21,muted if p else grey,1.5 if not p else 1)
    text(28,section+84,'First minus second',14,grey,True)
    text(1110,section+84,'Change in pp [95% interval]',14,grey,True,'end')
    for ix,(pair,d) in enumerate(paired.items()):
        q1=d['A-Dice'];a,b=q1['crossed'];y=y0+ix*41
        slope=q1['difference'];col=colors[0]
        text(28,y+5,pair.replace('-','  −  '),16,ink,True)
        text(150,y+5,str(q1['wins'])+'/5 positive',13,grey)
        ln(xx(a),y,xx(b),y,col,2.3)
        for val in (a,b):ln(xx(val),y-5,xx(val),y+5,col,1.6)
        circle(xx(slope),y,5,col)
        text(1110,y+5,f'{slope:+.2f}  [{a:+.2f}, {b:+.2f}]',16,ink,True,'end')
    ln(26,h-86,1110,h-86,muted)
    text(27,h-61,'Intervals use 20,000 paired draws of seeds and patients. They describe sensitivity within this cohort.',14,grey)
    text(27,h-38,'Local A-Dice includes background. Foreground scores use all eight competing channels. Old and new refer to the final stage.',14,grey)
    text(27,h-15,'All four scopes are shown. After reviewing three validation seeds, the selection criterion changed to highest mean A-Dice.',14,grey)
    xml+=['</g>','</svg>']
    (root/'scope.svg').write_text('\n'.join(xml)+'\n')
