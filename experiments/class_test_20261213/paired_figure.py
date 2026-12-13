"""Small vector chart based only on per-seed and aggregated scores."""
from pathlib import Path
from statistics import mean
from html import escape
import json
def generate(root=Path.cwd()):
    q=json.loads((root/'pairs.json').read_text(encoding='utf8'))
    rows={k:v['runs'] for k,v in q['scores'].items()}
    assert [v['seed'] for v in rows['ce']]==[1,2,3,4,5]==[v['seed'] for v in rows['uce']]
    ink='#183245';sub='#4c6575';ce='#98502b';uc='#007660';rule='#d8e1e6';light='#edf3f6'
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="800" viewBox="0 0 1080 800" role="img" aria-labelledby="t d">',
       '<title id="t">GPM paired retraining on the MMWHS test set</title>',
       '<desc id="d">Separate paired A-Dice scores, whole-heart old and new class Dice, and task-level trajectories. All results use five training seeds and nine test cases.</desc>',
       '<g font-family="Arial, Helvetica, sans-serif">']
    def rect(x,y,w,h,color):
        s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')
    def txt(x,y,v,size=15,color=ink,bold=False,anchor='start'):
        s.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(v))}</text>')
    def line(x,y,a,b,c=rule,w=1):
        s.append(f'<line x1="{x}" y1="{y}" x2="{a}" y2="{b}" stroke="{c}" stroke-width="{w}"/>')
    def point(x,y,b):
        if b=='ce':rect(x-5,y-5,10,10,ce)
        else:s.append(f'<circle cx="{x}" cy="{y}" r="6" stroke="white" stroke-width="1" fill="{uc}"/>')
    def series(b,k):return [r['metrics'][k] for r in rows[b]]
    def signed(x):return f'{x:+.2f}'.replace('-','−')
    rect(0,0,1080,800,'white')
    txt(38,34,'CLASS-CL     /     MMWHS CT      ·      5 PAIRED SEEDS      ·      9 TEST PATIENTS',14,uc,True)
    txt(38,78,'GPM under two supervision losses',32,ink,True)
    for x,arm,title in [(712,'ce','Cross-entropy'),(866,'uce','Unbiased CE')]:
        point(x,66,arm);txt(x+15,71,title,15,sub,True)
    line(38,104,1042,104)
    txt(38,141,'Task-conditioned A-Dice',20,ink,True)
    txt(564,141,'Whole-heart foreground Dice',20,ink,True)
    txt(38,166,'Each row uses the same seed and initial stage.',15,sub)
    txt(564,166,'Mean across structures and patient volumes.',15,sub)
    line(537,123,537,415)
    for x1,x2 in [(118,361),(697,934)]:
        for t in (0,25,50,75,100):
            x=x1+(x2-x1)*t/100
            line(x,205,x,402)
            txt(x,198,str(t),12,sub,anchor='middle')
    for x,desc in ((38,'Seed'),(412,'CE'),(461,'UCE'),(516,'Diff.')):
        txt(x,198,desc,12,sub,True,anchor='start' if x==38 else 'end')
    for j,(a,b) in enumerate(zip(series('ce','A-Dice'),series('uce','A-Dice'))):
        y=229+j*38
        txt(54,y+5,j+1,15,sub,True,'middle')
        line(118+a*2.43,y-2,118+b*2.43,y+2,'#9aafb8',2.3)
        point(118+a*2.43,y-2,'ce');point(118+b*2.43,y+2,'uce')
        txt(412,y+5,f'{a:.2f}',13,ce,True,'end')
        txt(461,y+5,f'{b:.2f}',13,uc,True,'end')
        txt(516,y+5,signed(b-a),13,ink,True,'end')
    txt(1033,198,'Dice (%)',12,sub,True,'end')
    for j,(k,title) in enumerate([('old','First 5 classes'),('new','Last 2 classes'),('foreground','All 7 classes')]):
        y=233+63*j
        txt(564,y+6,title,15,ink,True)
        for b,c,dy in [('ce',ce,-10),('uce',uc,10)]:
            v=mean(series(b,k))
            rect(697,y+dy-5,2.37*v,10,c)
            txt(1032,y+dy+5,f'{v:.2f}',14,c,True,'end')
    rect(35,421,1008,61,light)
    txt(49,446,'Mean paired change in A-Dice',15,ink,True)
    txt(49,467,'Unbiased CE minus cross-entropy',13,sub)
    d=q['paired']['A-Dice']
    txt(330,460,signed(d['difference'])+' pp',23,ink,True)
    txt(562,446,'95% resampling interval',15,ink,True)
    txt(562,467,'Patient and seed resampling',13,sub)
    txt(1028,460,'['+(', '.join(signed(a) for a in d['crossed']))+'] pp',20,ink,True,'end')
    txt(38,525,'Local Dice by training stage',20,ink,True)
    txt(38,551,'Scores include background. Columns follow the same target from its first evaluation to the final stage.',15,sub)
    x0=300;step=122
    for g,start,n in [('Task 1',0,3),('Task 2',3,2),('Task 3',5,1)]:
        x=x0+step*start
        line(x,576,x+step*n-8,576,sub,1.6)
        txt(x+step*n/2-4,597,g,15,ink,True,'middle')
    for i,(t,j) in enumerate(((0,0),(1,0),(2,0),(1,1),(2,1),(2,2))):
        x=x0+i*step
        txt(x+57,620,'After '+str(t+1),13,sub,anchor='middle')
        for idx,(branch,color) in enumerate([('ce',ce),('uce',uc)]):
            z=mean(r['d'][t][j] for r in rows[branch])
            y=632+idx*43
            rect(x,y,step-8,38,light)
            rect(x,y+34,(step-8)*z/100,4,color)
            txt(x+57,y+24,f'{z:.2f}',17,ink,True,'middle')
    for y,arm,title,color in [(655,'ce','Cross-entropy',ce),(698,'uce','Unbiased cross-entropy',uc)]:
        point(45,y-5,arm);txt(61,y,title,16,color,True)
    line(38,733,1042,733)
    txt(38,760,'Only the supervised loss differs from stage 2 onward. All 25 training stages were completed before scoring.',14,sub)
    txt(38,782,'The estimates are conditional on this previously evaluated cohort. Dice is reported in percent and changes in percentage points (pp).',14,sub)
    s+=['</g>','</svg>']
    (root/'paired.svg').write_text('\n'.join(s)+'\n',encoding='utf8')
if __name__=='__main__':generate()
