"""Final predictions, one row per target or acquisition group, same test case as before."""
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
if 'PAYLOAD' not in globals():PAYLOAD=P('private/data.zip').read_bytes()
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
 if key[:-1] in ('D4','O2'):names=['D41','O22']
 elif key[0]=='C':names=[k for k in data if k[0]=='C' and k[-1]==key[-1]]
 else:names=[key]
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

METHOD.update(gem='GEM',gpm='GPM',der='DER')
methods=json.loads(P('plan.json').read_text())['methods']
groups=[['MYO','LA','LV'],['RA','RV'],['AA','PA']]
for i,tag in enumerate(['CL1','C1','CV1']):
 assert [NAMES[j-1] for j in rows[tag]['labels']]==groups[i]
def triangle(c,x,y,r=1.8,h=4.3,clr='#344D61'):
 p=c.beginPath()
 p.moveTo(x,c.H-y)
 p.lineTo(x-r,c.H-y+h)
 p.lineTo(x+r,c.H-y+h)
 p.close()
 c.setFillColor(HexColor(clr))
 c.drawPath(p,fill=1,stroke=0)
def arrow(c,x,y,t):
 c.saveState()
 clr='#425A6D'
 c.setStrokeColor(HexColor(clr));c.setLineWidth(.82)
 c.line(x,c.H-y,x,c.H-t+2.6)
 triangle(c,x,t,2,4.7,clr)
 c.restoreState()
def rowtitle(c,i,ix,y,h,xnumber,xstart,left):
 key=KEYS[ix][i]
 text(c,xnumber,y+h/2,str(i+1),8.45,bold,col='#203D52')
 if i<len(KEYS[ix])-1:arrow(c,xnumber,y+h/2+7.4,y+h*1.5+1.7-7.4)
 if ix!=1:
  text(c,(left-3+xstart)/2,y+h/2,LABELS[key],7.95,limit=left-xstart-3)
 else:
  labels=groups[i]
  for j,lab in enumerate(labels):
   yy=y+h/2+(j-(len(labels)-1)/2)*10.5
   dot(c,xstart+7,yy,HEART[NAMES.index(lab)],2.88)
   text(c,xstart+13.6,yy,lab,7.9,align='left')
def render3d(c,k,x,y,h,angle='front',resolution=410):
 img=Image.open(P('private')/angle/(k+'.png')).convert('RGB')
 img=img.resize((resolution,resolution),Image.Resampling.LANCZOS)
 c.drawImage(ImageReader(img),x,c.H-y-h,h,h)
def compare(ix,filename,width=520.,left=69.,space=1.65,head=15.,linegap=1.7):
 keys=KEYS[ix]
 tag='DCO'[ix]
 cols=['reference']+methods[tag]
 if tag=='O':cols.insert(7,cols.pop(cols.index('der')))  # Keep shared columns aligned.
 assert len(cols)==10 and len(set(cols))==10
 xstart=23.0
 xnumber=9.75
 split=4.0
 step=(width-left-2*split-space*7)/10
 add=step+4. if ix==1 else 0
 H=head+len(keys)*step+(len(keys)-1)*linegap+add+.4
 c=make(filename,width,H)
 fs=7.73
 text(c,xnumber,5.45,'Task',fs,limit=19.5)
 text(c,(left-3+xstart)/2,5.45,['Site','Labels','Target'][ix],fs)
 xs=[];x=left
 for j,k in enumerate(cols):
  xs.append(x)
  text(c,x+.5*step,5.45,METHOD[k],fs,limit=step-.35)
  x+=step+(split if j==0 or j==8 else space)
 assert abs(xs[-1]+step-width)<1.e-5
 rule(c,.2,width-.2,12.0,'#52616A',.48)
 for i,short in enumerate(keys):
  q=name_for(short)
  y=head+i*(step+linegap)
  assert set(cols[1:])==set(rows[q]['methods'])
  rowtitle(c,i,ix,y,step,xnumber,xstart,left)
  for k,x in zip(cols,xs):
   l,t,s=viewport(q,'fit',True)
   mask=data[q][k]
   assert np.count_nonzero(mask[t:t+s,l:l+s])==np.count_nonzero(mask)
   show(c,q,k,x,y,step,.82 if ix==1 else .85)
 if ix==1:
  y+=step+4
  rule(c,.2,width-.2,y-1.75,'#9AA7AF',.35)
  text(c,(left-3)/2,y+step/2,'3D mesh',8.15)
  for x,k in zip(xs,cols): render3d(c,k,x,y,step)
 finish(c)
 print(filename,'tile',round(step,2),'height',round(H,1))
def runall():
 assert viewport('D41','fit',True)==viewport('O22','fit',True)
 compare(0,'sites_final')
 compare(1,'heart_final')
 compare(2,'organs_final')
if __name__=='__main__':runall()
