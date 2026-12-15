"""Generate order-dispersion and per-order panels from the fixed-seed CSV.

Run from the study directory with Python 3 and ReportLab. Matplotlib
provides fallback typefaces on systems without Arial installed.
"""
from pathlib import Path
import csv,math,statistics as st
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
for alias,fname in [('OA','Arial'),('OB','Arial Bold')]:
    pp=Path('/System/Library/Fonts/Supplemental')/(fname+'.ttf')
    if not pp.exists():
        from matplotlib import font_manager
        pp=font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight='bold' if alias=='OB' else 'regular'))
    fonts.registerFont(TTFont(alias,str(pp)))
INK='#121212';WHITE='#FFFFFF'
METHODS=['SGD','Online EWC','ER']
LABELS=['SGD','EWC','ER']
HUES=['#575A60','#2168AC','#18835F']
LETTERS='ABCDEFGHIJ'
def color_mix(a,b,q):
    q=max(0.,min(1.,q))
    return '#'+''.join('%02x'%round((1-q)*int(a[i:i+2],16)+q*int(b[i:i+2],16))for i in (1,3,5))
def text(x,y,s,size=8.35,pos='c',clr=INK,weight=False):
    cv.setFillColor(HexColor(clr));cv.setFont('OB'if weight else 'OA',size)
    {'c':cv.drawCentredString,'l':cv.drawString,'r':cv.drawRightString}[pos](x,H-y,str(s))
def line(x,y,u,v,c=INK,lw=.6,dash=None):
    cv.setStrokeColor(HexColor(c));cv.setLineWidth(lw);cv.setDash(dash or [])
    cv.line(x,H-y,u,H-v);cv.setDash([])
def rect(x,y,w,h,c=WHITE,edge=None,width=.5):
    if c:cv.setFillColor(HexColor(c))
    if edge:cv.setStrokeColor(HexColor(edge))
    cv.setLineWidth(width);cv.setDash([])
    cv.rect(x,H-y-h,w,h,stroke=int(bool(edge)),fill=int(bool(c)))
def dot(x,y,clr,r=2):
    cv.setFillColor(HexColor(color_mix(WHITE,clr,.29)))
    cv.setStrokeColor(HexColor(clr));cv.setLineWidth(.72);cv.setDash([])
    cv.circle(x,H-y,r,fill=1,stroke=1)
def span(x,y,half,bar=2.25):
    line(x-half,y,x+half,y,INK,1.05)
    for a in (x-half,x+half):line(a,y-2.45,a,y+2.45,INK,.87)
    cv.setFillColor(HexColor(INK));cv.setStrokeColor(HexColor(WHITE));cv.setLineWidth(.46)
    p=cv.beginPath()
    for k in range(4):
        (p.moveTo if not k else p.lineTo)(x+bar*1.36*math.sin(k*math.pi/2),H-y+bar*1.36*math.cos(k*math.pi/2))
    p.close();cv.drawPath(p,stroke=1,fill=1)
def start(path,ttl,height):
    global cv,H
    H=height
    cv=Canvas(str(path),pagesize=(524,H+4),pageCompression=1,invariant=1,initialFontName='OA')
    cv.setTitle(ttl);cv.setCreator('ReportLab');cv.translate(2,2)
    cv.setLineJoin(1);cv.setLineCap(1)
def finish():cv.showPage();cv.save()
def read_order(path):
    with Path(path).open(encoding='utf-8-sig',newline='')as f:
        data=[r for r in csv.DictReader(f) if r['evaluation']=='legacy']
    assert len(data)==30
    assert all(r['seed']=='1'and sorted(r['sequence'])==list('123456')for r in data)
    rec={(r['order'],r['method']):r for r in data}
    assert len(rec)==30
    orders={i:rec[i,METHODS[0]]['sequence']for i in LETTERS}
    for (i,m),q in rec.items():assert q['sequence']==orders[i]
    assert len(set(orders.values()))==10
    v={f:{m:[float(rec[i,m][f])for i in LETTERS]for m in METHODS}for f in ('A-Dice','BWTR')}
    assert all(math.isfinite(val)for col in v.values()for vals in col.values()for val in vals)
    return orders,v
def nice_scale(values,force_zero=False):
    if force_zero:bounds=[0]+list(values)
    else:bounds=list(values)
    lo=min(bounds);hi=max(bounds);d=max(1e-6,hi-lo)
    options=[i*10**ex for ex in range(-2,4)for i in [1.,2.,2.5,5.]]
    unit=min(options,key=lambda t:abs(round(d/t)-4.4))
    if force_zero:unit=min(options,key=lambda a:abs(d/a-2.0))
    a=0 if force_zero else math.floor((lo-d*.025)/unit)
    b=math.ceil((hi+d*.025)/unit)
    return [round(i*unit,6)for i in range(a,b+1)]
def swarm(coords):
    # Dodge only in the perpendicular direction. Horizontal distances are unaltered.
    put=[]
    for x in sorted(coords):
        choices=[0]+[dy*k for dy in (3.97,7.94,11.91,15.88,19.85)for k in (1,-1)]
        candidates=[d for d in choices if all((x-u)**2+(d-v)**2>3.95**2 for u,v in put)]
        assert candidates
        put.append((x,candidates[0]))
    offset=(min(y for x,y in put)+max(y for x,y in put))/2
    return [(x,y-offset)for x,y in put]
def dispersion(d,out):
    start(out/'orders.pdf','Order sensitivity for ten permutations at a fixed training seed',148)
    for col,metric in enumerate(('A-Dice','BWTR')):
        x=31+263*col;w=150;begin=x+w+14;side=38
        vals=d[metric]
        sds=[st.stdev(vals[m])for m in METHODS]
        spans=[s for m in METHODS for s in [*vals[m],st.mean(vals[m])-st.stdev(vals[m]),st.mean(vals[m])+st.stdev(vals[m])]]
        ticks=nice_scale(spans)
        scale=lambda q:x+4+(w-8)*(q-ticks[0])/(ticks[-1]-ticks[0])
        # Both panels use the same physical length for one percentage point of SD.
        sdmax=max(1,math.ceil(max(st.stdev(v)for group in d.values()for v in group.values())))
        top=17;bottom=112;step=(bottom-top)/3
        text(x+w/2,9.4,('('+('ab'[col])+')  '+metric+' (%)'),9.45)
        text(begin+side*.65,9.4,'SD (pp)',8.9)
        for q in ticks:
            xx=scale(q)
            line(xx,top,xx,bottom,'#C2C2C2',.44,[1.8,1.8])
            line(xx,bottom,xx,bottom+2.2,INK,.5)
            text(xx,bottom+11,('%g'%q).replace('-','−'),8.15)
        line(x,top,x,bottom);line(x,bottom,x+w,bottom)
        line(begin,top,begin,bottom,'#5A5A5A',.56)
        for j,m in enumerate(METHODS):
            center=top+step*(.5+j)
            v=vals[m];mu=st.mean(v);sd=sds[j];c=HUES[j]
            text(x-4.8,center+2.93,LABELS[j],8.55,'r')
            if j>0:line(x+.3,top+step*j,x+w,top+step*j,'#DADADA',.45)
            pts=swarm([scale(t)for t in v])
            assert max(abs(h)for _,h in pts)<9
            for xx,h in pts:dot(xx,center-4.85+h,c,1.78)
            span(scale(mu),center+7.65,scale(mu+sd)-scale(mu))
            width=side*sd/sdmax
            rect(begin,center-3.4,width,6.8,color_mix(WHITE,c,.76),c,.45)
            text(begin+width+3.2,center+2.92,f'{sd:.2f}',8.06,'l')
    rect(185,130.4,150,14.2,None,INK,.5)
    dot(195,137.4,'#454545',1.85)
    text(202,140.45,'One order',8.45,'l')
    span(264,137.4,8.4)
    text(278,140.45,'Mean ± SD',8.45,'l')
    finish()
def greens(q):
    palette=['#F7FCF5','#CBEAC1','#7BC87C','#2B974C','#00612E']
    v=max(0,min(3.999,4*q));i=int(v)
    return color_mix(palette[i],palette[i+1],v-i)
def details(orders,d,out):
    start(out/'permutations.pdf','Physical site order and final scores at seed one',170)
    cols=[(37,142,'(a)  Site by position'),(193,151,'(b)  A-Dice (%)'),(361,151,'(c)  BWTR (%)')]
    text(17,24.6,'Order',8.5)
    for j,(x,w0,ttl)in enumerate(cols):
        text(x+w0/2,9.6,ttl,9.3)
        labels=list('123456') if not j else LABELS
        cw=w0/len(labels)
        for i,k in enumerate(labels):text(x+cw*(i+.5),24.6,k,8.3)
        if j:
            values=d[('A-Dice','BWTR')[j-1]]
            v0=min(min(q)for q in values.values());v1=max(max(q)for q in values.values())
            assert v1>v0
        for t,code in enumerate(LETTERS):
            y=29+t*13.8
            if not j:text(17,y+9.85,code,8.6)
            for k in range(len(labels)):
                if j==0:
                    label=orders[code][k]
                    shade=['#D3E4F0','#FCE2CE','#D3EDDA','#F4D3D2','#E0DAF1','#F3EACB'][int(label)-1]
                    fg=INK
                else:
                    val=values[METHODS[k]][t]
                    label=f'{val:.2f}'.replace('-','−')
                    p=(val-v0)/(v1-v0)
                    shade=greens(.04+.87*p)
                    rgb=[int(shade[u:u+2],16)/255 for u in (1,3,5)]
                    luminance=sum(q*((v+.055)/1.055)**2.4 if v>.04045 else q*v/12.92 for q,v in zip([.2126,.7152,.0722],rgb))
                    fg=WHITE if luminance<.179 else '#000000'
                rect(x+cw*k,y,cw,13.8,shade,WHITE,.57)
                text(x+cw*(k+.5),y+9.85,label,8.45,'c',fg)
            if t and not t%2:line(x,y,x+w0,y,'#707070',.44)
        rect(x,29,w0,138,None,'#545454',.48)
    finish()
def build(path,out):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    orders,data=read_order(path)
    dispersion(data,out)
    details(orders,data,out)
if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    build(root/'tables/scores.csv',root/'figures')
