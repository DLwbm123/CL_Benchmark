"""Scientific image grids for final checkpoints. Input is a private stream of selected 2-D arrays."""
from pathlib import Path as P
import io,os,sys,zipfile,json
import numpy as np
from PIL import Image
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.colors import HexColor
from pypdf import PdfReader,PdfWriter
from functools import lru_cache
if 'OUT' not in globals():OUT=P(os.environ.get('FIGURES','plots'))
OUT.mkdir(exist_ok=True)
if 'PAYLOAD' not in globals():PAYLOAD=sys.stdin.buffer.read()
data={}
with zipfile.ZipFile(io.BytesIO(PAYLOAD))as z:
 rows=json.loads(z.read('rows.json'))
 for n in rows:
  with np.load(io.BytesIO(z.read('plane-'+n+'.npz')),allow_pickle=False)as p:
   data[n]={k:p[k]for k in p.files}
del PAYLOAD
fonts=P(os.environ.get('FONT_DIR','/System/Library/Fonts/Supplemental'))
if (fonts/'Arial.ttf').is_file() and (fonts/'Arial Bold.ttf').is_file():
 for name,file in [('regular','Arial.ttf'),('bold','Arial Bold.ttf')]:
  pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
 reg,bold='regular','bold'
else:reg,bold='Helvetica','Helvetica-Bold'
# Boundaries interpolated at 0.5, without removing small components.
def curves(mask):
 g=np.pad(mask.astype('uint8'),1)
 cell=g[:-1,:-1]+2*g[:-1,1:]+4*g[1:,1:]+8*g[1:,:-1]
 segments=[[],[(3,0)],[(0,1)],[(3,1)],[(1,2)],[(3,0),(1,2)],[(0,2)],[(3,2)],
           [(2,3)],[(0,2)],[(0,1),(2,3)],[(1,2)],[(1,3)],[(0,1)],[(0,3)],[]]
 links={}
 for y,x in np.argwhere((cell!=0)&(cell!=15)):
  u,v=2*int(x),2*int(y)
  edges=((u,v-1),(u+1,v),(u,v+1),(u-1,v))
  for l,r in segments[cell[y,x]]:
   a,b=edges[l],edges[r]
   links.setdefault(a,[]).append(b);links.setdefault(b,[]).append(a)
 paths=[]
 while links:
  first=next(iter(links));curr=first;prev=None;chain=[]
  while True:
   a,b=links.pop(curr);chain.append(curr)
   prev,curr=curr,b if prev==a else a
   if curr==first:break
  assert len(chain)>=4
  paths.append(chain)
 return paths
# Each row uses one display window and one spatial transform for every method.
WIN={'D1':(-.86,2.64),'D2':(-.91,3.78),'D3':(-1.21,1.88),'D4':(-1.26,1.86),
     'D5':(-1.33,2.46),'D6':(-1.13,3.08),'C':(.50,1.24),'CV':(.50,1.24),'CL':(.50,1.24),
     'O1':(-.61,1.68),'O2':(-1.26,1.86),'O3':(.76,1.70),'O4':(-.42,4.30)}
def orient(x,key):
 if key=='O3':return np.flipud(x)
 if key[0]=='D' or key=='O2':return np.rot90(x,-1)
 return np.rot90(x,1)
for n,pack in data.items():
 for k,a in pack.items():
  assert a.shape==(256,256)
  pack[k]=np.ascontiguousarray(orient(a,n[:-1]))
 assert np.isfinite(pack['image']).all()
assert all(np.array_equal(data['O22'][k],data['D41'][k]) for k in ('image','reference'))
COLOUR={'D':'#78EC89','O1':'#35DDD7','O2':'#78EC89','O3':'#FF9955','O4':'#FFDA4A'}
HEART=['#60DB86','#35DDD7','#FF647B','#FF9949','#56A9FF','#FFE254','#E28BFA']
NAMES=['MYO','LA','LV','RA','RV','AA','PA']
INK='#121720'
def edge_colour(key,l):
 return HEART[l-1] if key[0]=='C' else COLOUR['D' if key[0]=='D'else key[:-1]]
def labelset(key,whole):
 return range(1,8)if key[0]=='C'else [1]
@lru_cache(None)
def lines(key,idx,l):return curves(data[key][idx]==l)
@lru_cache(None)
def image(key):
 lo,hi=WIN[key[:-1]]
 pixels=np.rint(255*np.clip((data[key]['image']-lo)/(hi-lo),0,1)).astype('uint8')
 return ImageReader(Image.fromarray(pixels))
@lru_cache(None)
def viewport(key,mode,whole):
 if mode=='all':return 0,0,256
 if key[:-1] in ('D4','O2'):names=['D41','O22','D42','O21']
 elif key[0]=='C':names=[k for k in data if k[0]=='C' and k[-1]==key[-1]]
 else:names=[key[:-1]+'1',key[:-1]+'2']
 box=np.zeros((256,256),bool)
 for n in names:
  for k,x in data[n].items():
   if k!='image' and (mode=='fit' or k=='reference'):box|=x>0
 pos=np.argwhere(box)
 low,high=pos.min(0),pos.max(0)+1
 cy,cx=(low+high)/2
 edge=int(min(256,max(165,(high-low).max()+18))) if mode=='fit'else int(min(256,max(114,(high-low).max()*1.40)))
 left,top=np.clip(np.round([cx-edge/2,cy-edge/2]),0,256-edge).astype(int)
 if mode=='fit':assert box.sum()==box[top:top+edge,left:left+edge].sum()
 return int(left),int(top),edge
def make(name,w,h):
 c=Canvas(str(OUT/(name+'.pdf')),pagesize=(w,h),pageCompression=1,invariant=1)
 c.H=h;c.W=w;c.setCreator('Scientific figures');c.setAuthor('');c.setTitle('Continual medical image segmentation')
 return c
def text(c,x,y,s,pt=8,font=None,col=INK,align='center',limit=None):
 font=font or reg
 width=pdfmetrics.stringWidth(s,font,pt)
 if limit is not None:assert width<=limit,(s,width,limit)
 c.saveState()
 c.setFillColor(HexColor(col));c.setFont(font,pt)
 x=x if align=='left'else x-width if align=='right'else x-width/2
 assert x>=-.1 and x+width<=c.W+.1 and y-pt*.3>0 and y+pt*.4<=c.H,(s,x,y)
 c.drawString(x,c.H-y-pt*.33,s)
 c.restoreState()
 return width
def rule(c,x1,x2,y,col='#82909A',width=.4):
 c.saveState();c.setLineWidth(width);c.setStrokeColor(HexColor(col));c.line(x1,c.H-y,x2,c.H-y);c.restoreState()
def dot(c,x,y,col,r=2.7):
 c.saveState();c.setFillColor(HexColor(col));c.setStrokeColor(HexColor('#475361'));c.setLineWidth(.25)
 c.circle(x,c.H-y,r,fill=1,stroke=1);c.restoreState()
CODES=['#41D2A2','#FF9A50','#62A8FF','#E77BDA']
def tile(c,key,idx,x,y,w,mode='fit',whole=False,guide=True,style=0,emphasis=1):
 left,top,edge=viewport(key,mode,whole)
 factor=w/edge
 X=x-left*factor
 Y=c.H-y+top*factor
 c.saveState()
 p=c.beginPath();p.rect(x,c.H-y-w,w,w);c.clipPath(p,stroke=0,fill=0)
 c.drawImage(image(key),X,Y-256*factor,256*factor,256*factor)
 c.setLineJoin(1);c.setLineCap(1)
 def contour(k,l,clr,alpha,width,dashed=False):
  parts=lines(key,k,l)
  if not parts:return
  p=c.beginPath()
  for part in parts:
   a,b=part[0];p.moveTo(X+a*.5*factor,Y-b*.5*factor)
   for a,b in part[1:]:p.lineTo(X+a*.5*factor,Y-b*.5*factor)
   p.close()
  c.saveState()
  if alpha:
   c.setFillColor(HexColor(clr));c.setFillAlpha(alpha)
   c.drawPath(p,stroke=0,fill=1,fillMode=0)
  if dashed:c.setDash([1.40,1.34],0)
  c.setLineWidth((width+.37)*emphasis);c.setStrokeColor(HexColor('#080D13'));c.setStrokeAlpha(.70)
  c.drawPath(p,stroke=1,fill=0)
  c.setLineWidth(width*emphasis);c.setStrokeColor(HexColor(clr));c.setStrokeAlpha(1.)
  c.drawPath(p,stroke=1,fill=0)
  c.restoreState()
 if idx=='image':c.restoreState();return
 ref=idx=='reference'
 for l in (range(1,5) if style==2 else labelset(key,whole)):
  color=CODES[l-1] if style==2 else '#FFFFFF' if style==3 else edge_colour(key,l)
  contour(idx,l,color,.65 if style==2 and l>1 else .49 if style==2 else .22 if style==3 else .42 if key[0]=='C' else .40,.44 if style==2 else .61 if key[0]=='C' else .76)
 if guide and not ref:
  for l in labelset(key,whole):contour('reference',l,'#FFFFFF',0,.48,True)
 c.restoreState()
def finish(c):
 c.showPage();c.save()
def legend(c,y,items,pt=7.4,sep=16):
 span=[pdfmetrics.stringWidth(v,reg,pt)+(18 if k=='dash'else 10) for k,v in items]
 x=(c.W-sum(span)-sep*(len(items)-1))/2
 for (col,v),w in zip(items,span):
  if col=='dash':
   c.saveState();c.setStrokeColor(HexColor('#34414A'));c.setLineWidth(1.1);c.setDash([2.4,1.9],0);c.line(x,c.H-y,x+13,c.H-y);c.restoreState()
   pad=18
  else:dot(c,x+3,y,col,2.8);pad=10
  text(c,x+pad,y,v,pt,align='left');x+=w+sep

METHOD={'image':'Image','reference':'Reference','sgd':'Sequential','ewc_on':'Online EWC','er':'ER','dan':'DAN',
 'ted':'TED','cauaug':'CauAug','mib':'MiB','ewf':'EWF','clnet':'CLNet','joint':'Joint'}
TITLES=['(a)  Domain-CL','(b)  Class-CL','(c)  Organ-CL']
KEYS=[['D1','D2','D3','D4','D5','D6'],['CL','C','CV'],['O1','O2','O3','O4']]
LABELS={'D1':'BIDMC','D2':'HK','D3':'ISBI','D4':'UCL','D5':'ISBI 1.5','D6':'I2CVB','CL':'Left heart','C':'Right heart',
        'CV':'Great vessels','O1':'Left atrium','O2':'Prostate','O3':'Liver','O4':'Brain tumor'}
COMMON=['sgd','ewc_on','er','dan']
SPEC=['ted','mib','clnet']
def name_for(key,example=1):
 return key+str(3-example if key=='O2' else example)
def show(c,name,key,x,y,w,alpha=1,mode='fit',guide=False):
 tile(c,name,key,x,y,w,mode,True,guide and name[0]!='C',0,alpha)
def color_legend(c,y,center=None,pt=7.8,space=12):
 if center is None:center=c.W/2
 c.saveState();c.translate(center-c.W/2,0)
 legend(c,y,list(zip(HEART,NAMES)),pt,space)
 c.restoreState()

def compact(filename='previous_tasks',ex=1,err=False):
 W=522.;m=56.;small=1.45;big=5.
 sz=(W-m-7*small-2*big)/10
 top=28;h=top+7*sz+small*4+big*2+11+17
 c=make(filename,W,h)
 xm=m
 for ix,group in enumerate(KEYS):
  cols=group[:-1]
  width=sz*len(cols)+small*(len(cols)-1)
  text(c,xm+width/2,5.45,TITLES[ix],9.35,bold,limit=width)
  rule(c,xm,xm+width,12)
  for i,key in enumerate(cols):
   q=name_for(key,ex)
   x=xm+i*(sz+small)
   text(c,x+sz/2,19.65,LABELS[key],7.8,limit=sz+1)
   y=top
   for r,k in enumerate(['reference']+COMMON+[SPEC[ix],'joint']):
    if r==5:
     if i==0:
      side=(width-pdfmetrics.stringWidth(METHOD[k],bold,8.25))/2-5
      rule(c,xm,xm+side,y+5,'#96A1AC',.38)
      rule(c,xm+width-side,xm+width,y+5,'#96A1AC',.38)
      text(c,xm+width/2,y+5,METHOD[k],8.25,bold)
     y+=11
    if ix==0 and i==0:
     if r!=5:text(c,m-6,y+sz/2,METHOD[k],8.05,align='right',limit=m-6)
     else:text(c,m-6,y+sz/2,'Specialized',8.05,align='right',limit=m-6)
    if err and k=='reference':tile(c,q,k,x,y,sz,'fit',True,False,3,.86)
    elif err:tile(c,q,k+'_diff',x,y,sz,'fit',True,False,2,.83)
    else:show(c,q,k,x,y,sz,.89)
    y+=sz+(big if r in (0,5) else small)
   assert abs(y-small+17-h)<.01
  xm+=width+big
 if err:
  legend(c,h-6.1,list(zip(CODES,['Correct foreground','Missed foreground','False positive','Wrong structure'])),7.85,18)
 else:
  text(c,94,h-6.1,'Cardiac CT',7.85,align='left')
  color_legend(c,h-6.1,center=284,space=15)
 finish(c)

def sheet(ix,filename):
 W=522;left=52.;small=1.40;gap=3.95;vertical=1.5;space=4.2;hh=26.
 keys=KEYS[ix]
 names=['image','reference']+rows[name_for(keys[0])]['methods']
 N=len(names)
 sz=(W-left-2*gap-(N-3)*small)/N
 H=hh+len(keys)*(2*sz+vertical)+space*(len(keys)-1)
 c=make(filename,W,H)
 text(c,0,5.6,TITLES[ix],9.25,bold,align='left')
 if ix==1:color_legend(c,5.7,center=W-170,pt=7.5,space=13)
 rule(c,0,W,12,'#65717B',.43)
 x=left;xs=[]
 for h,k in enumerate(names):
  xs.append(x)
  text(c,x+sz*.5,18.85,METHOD[k],7.85,limit=sz-.15)
  x+=sz+(gap if h in [1,N-2] else small)
 assert abs(x-small-W)<.01
 y=hh
 for n,key in enumerate(keys):
  if n:
   if n==len(keys)-1:rule(c,0,W,y+space/2,'#72818D',.48)
   y+=space
  center=y+sz+vertical/2.
  caption=LABELS[key]
  if key=='CV':caption='AA and PA'
  text(c,left*.5-1.8,center-5.4,caption,8.0,limit=left-3)
  text(c,left*.5-1.8,center+5.4,'Task '+str(n+1),7.55,col='#46525D')
  for ex in [1,2]:
   q=name_for(key,ex)
   assert names[2:]==rows[q]['methods']
   for x,k in zip(xs,names):show(c,q,k,x,y,sz,.91)
   y+=sz+(vertical if ex==1 else 0)
 assert abs(y-H)<.01
 finish(c)

def error_map(filename='error_patterns',ex=1):
 # Recode only for the error view. Keep the original mask and the same sampling and display geometry.
 for sheet_id,group in enumerate(KEYS):
  for key in group:
   q=name_for(key,ex)
   gt=data[q]['reference']
   for name in rows[q]['methods']:
    pred=data[q][name]
    m=np.zeros_like(pred)
    m[(gt>0)&(gt==pred)]=1
    m[(gt>0)&(pred==0)]=2
    m[(gt==0)&(pred>0)]=3
    m[(gt>0)&(pred>0)&(gt!=pred)]=4
    assert np.array_equal(m>0,(gt>0)|(pred>0))
    data[q][name+'_diff']=m
 compact(filename,ex,True)

def catalog():
 assert len(data)==26
 for name,row in rows.items():
  assert set(data[name])==set(['image','reference']+row['methods'])
  left,top,edge=viewport(name,'fit',True)
  for k in ['reference']+row['methods']:
   mask=data[name][k]
   assert np.count_nonzero(mask[top:top+edge,left:left+edge])==np.count_nonzero(mask)
 assert viewport('D41','fit',True)==viewport('O22','fit',True)
 compact()
 compact('previous_tasks_2',2)
 for i,n in enumerate(['sites','heart','organs']):sheet(i,n)
 error_map()
 error_map('error_patterns_2',2)
 titles=[('previous_tasks','Final predictions on earlier tasks'),('error_patterns','Error types on earlier tasks'),
         ('sites','All six prostate MRI sites'),('heart','All three cardiac tasks'),('organs','All four organ tasks')]
 if os.environ.get('SEQUENCE_PANEL'):titles.append((None,'LoRA expansion at site B'))
 writer=PdfWriter()
 for title,headline in titles:
  f=OUT/(title+'.pdf') if title else P(os.environ['SEQUENCE_PANEL'])
  page=PdfReader(str(f))
  assert len(page.pages)==1
  writer.add_page(page.pages[0])
  writer.add_outline_item(headline,len(writer.pages)-1)
 writer.add_metadata({'/Title':'Final segmentation on earlier tasks','/Author':''})
 with (OUT/'review.pdf').open('wb')as f:writer.write(f)
 print('panels',len(titles),'input planes',len(data),'panels including references and inputs',sum(2+len(row['methods'])for row in rows.values()))
if __name__=='__main__':catalog()
