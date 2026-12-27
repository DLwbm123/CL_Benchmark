"""Draw matched image grids from eight private 2-D planes. No network or identifiers."""
from pathlib import Path as P
import numpy as np
import io,zipfile,json,os
from PIL import Image
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from reportlab.lib.colors import HexColor
from pypdf import PdfReader,PdfWriter,Transformation
if 'ORIGINAL' not in globals():ORIGINAL=P(os.environ['RECOVERY_PDF']) if os.environ.get('RECOVERY_PDF') else None
from functools import lru_cache
if 'OUT' not in globals():OUT=P(os.environ.get('FIGURES','plots'))
OUT.mkdir(exist_ok=True)
if 'PAYLOAD' not in globals():
 import sys
 PAYLOAD=sys.stdin.buffer.read()
data={}
with zipfile.ZipFile(io.BytesIO(PAYLOAD)) as z:
 rows=json.loads(z.read('rows.json'))
 for name in rows:
  with np.load(io.BytesIO(z.read('plane-'+name+'.npz')),allow_pickle=False)as p:
   data[name]={k:p[k]for k in p.files}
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
# Window endpoints are in the units of normalized model inputs, used for display only.
WIN={'D':(-1.26,1.86),'C':(.50,1.24),'CV':(.50,1.24),'CL':(.50,1.24),'O1':(-.61,1.37),'O2':(-1.035,1.75),
     'O3':(.76,1.70),'O4':(-.42,4.3),'F':(-1.34,1.96)}
def orient(x,key):
 if key=='O3':return np.flipud(x)
 if key in ('D','F','O2'):return np.rot90(x,-1)
 return np.rot90(x,1)
for name,pack in data.items():
 for key,x in pack.items():
  assert x.shape==(256,256)
  pack[key]=np.ascontiguousarray(orient(x,name))
 assert np.isfinite(pack['image']).all()
COLOUR={'D':'#7CE888','F':'#7CE888','O1':'#54CFFF','O2':'#7CE888','O3':'#FF9A62','O4':'#FFD34E'}
HEART=['#60DB86','#35DDD7','#FF647B','#FF9949','#56A9FF','#FFE254','#E28BFA']
NAMES=['MYO','LA','LV','RA','RV','AA','PA']
INK='#131922'
def edge_colour(key,l):
 return HEART[l-1] if key in ('C','CV','CL') else COLOUR[key]
def labelset(key,whole):
 if key in ('C','CV','CL'):return range(1,8) if whole else [4,5]
 return [1]
@lru_cache(None)
def lines(key,idx,l):return curves(data[key][idx]==l)
@lru_cache(None)
def image(key):
 lo,hi=WIN[key]
 pixels=np.rint(255*np.clip((data[key]['image']-lo)/(hi-lo),0,1)).astype('uint8')
 return ImageReader(Image.fromarray(pixels))
@lru_cache(None)
def viewport(key,mode,whole):
 box=np.isin(data[key]['reference'],list(labelset(key,whole)))
 if mode=='all':return 0,0,256
 if mode=='fit':
  for name,x in data[key].items():
   if name!='image':box|=np.isin(x,list(labelset(key,whole)))
 xy=np.argwhere(box)
 low,high=xy.min(0),xy.max(0)+1
 cy,cx=(low+high)/2
 if mode=='fit':
  edge=int(min(256,(high-low).max()+18))
  if key=='C' and not whole:edge=max(134,edge)
 else:edge={'D':122,'O1':125,'O2':132,'O3':161,'O4':177,'F':119,'C':146,'CV':146,'CL':155}[key]
 left,top=np.clip(np.round([cx-edge/2,cy-edge/2]),0,256-edge).astype(int)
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
CODES=['#64E3A5','#FF9854','#56B7FF']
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
 ref=idx=='reference'
 for l in (range(1,4) if style==2 else labelset(key,whole)):
  color=CODES[l-1] if style==2 else edge_colour(key,l)
  contour(idx,l,color,.62 if style==2 and l>1 else .40 if whole else .33,.44 if style==2 else .62 if whole else .75)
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
def comparison(name,mode,stage=True):
 W=522;gap=1.5;block=5;left=53
 size=(W-left-3*gap-3*block)/7
 pos=[left]+[left+size+block+q*(2*size+gap+block)+m*(size+gap)for q in range(3)for m in [0,1]]
 hh=26;ygap=6;smallgap=3;foot=17
 H=4*size+3*hh+2*ygap+smallgap+foot
 c=make(name,W,H)
 y=0
 for section,v in enumerate([('(a)  Domain-CL',['D'],['Sequential','CauAug','TED']),
 ('(b)  Class-CL',['C'],['Sequential','EWF','MiB']),
 ('(c)  Organ-CL',['O1','O3'],['Sequential','ER','DAN'])]):
  title,keys,methods=v
  text(c,0,y+5.5,title,9.1,bold,align='left')
  rule(c,0,left+size,y+12)
  text(c,left+size/2,y+18.85,'Reference',8.15)
  if stage:text(c,(left-6)/2,y+18.85,'Target',8.15)
  for n,m in enumerate(methods):
   x=pos[1+n*2];text(c,x+size+gap*.5,y+5.5,m,9.1,bold)
   rule(c,x,x+2*size+gap,y+12)
   for r in range(2):
    text(c,pos[n*2+r+1]+size/2,y+18.85,['Acquisition','Final'][r],8.15)
  y+=hh
  for index,key in enumerate(keys):
   if index:y+=smallgap
   target={'D':'Prostate','C':'RA and RV','O1':'Left atrium','O3':'Liver'}[key]
   text(c,(left-6)/2,y+size/2-(5 if stage else 0),target,8.3,limit=left-3)
   if stage:
    t1,t2=[p[1]for p in rows[key]['groups'][:2]]
    text(c,(left-6)/2,y+size/2+5.5,f'{t1} → {t2}',7.85,col='#455364')
   tile(c,key,'reference',pos[0],y,size,mode)
   for idx,(k,t)in enumerate(rows[key]['groups']):
    tile(c,key,f'{k}_{t}',pos[1+idx],y,size,mode,False,True)
   y+=size
  if section<2:y+=ygap
 legend(c,H-6.0,[('dash','Reference contour'),(COLOUR['D'],'Prostate'),(HEART[3],'Right atrium'),(HEART[4],'Right ventricle'),(COLOUR['O1'],'Left atrium'),(COLOUR['O3'],'Liver')],7.9,17)
 finish(c)
def supplement(name,mode='fit'):
 W=522;gap=1.5;block=4.4;left=54
 sz=(W-left-6*gap-2*block)/9
 pos=[left]+[left+sz+block+k*(sz+gap)for k in range(7)]+[W-sz]
 hh=26;ygap=2.8;groupgap=8;foot=15
 H=3*hh+8*sz+5*ygap+2*groupgap+foot
 c=make(name,W,H)
 y=0
 for n,(desc,keys,variant) in enumerate([('(a)  Domain-CL',['D'],'TED'),
 ('(b)  Class-CL',['CL','C','CV'],'MiB'),
 ('(c)  Organ-CL',['O1','O2','O3','O4'],'CLNet')]):
  text(c,0,y+5.4,desc,9.1,bold,align='left')
  rule(c,0,W,y+12.0,'#75828B',.48)
  for k,l in enumerate(['Reference','Sequential','Online EWC','ER','GEM','GPM','DAN',variant,'Joint']):
   text(c,pos[k]+sz/2,y+18.7,l,7.95,limit=sz)
  y+=hh
  for k,key in enumerate(keys):
   if k:y+=ygap
   group=rows[key]['extra']
   assert len(group)==8
   title={'D':['Prostate'],'CL':['Left heart'],'C':['Right heart'],'CV':['Great vessels'],'O1':['Left atrium'],'O2':['Prostate'],'O3':['Liver'],'O4':['Brain tumor']}[key]
   for l,label in enumerate(title):text(c,(left-4)/2,y+sz/2+10*(l-(len(title)-1)/2),label,7.7,limit=left-2)
   for h,idx in enumerate(['reference']+[f'{k}_{t}'for k,t in group]):
    tile(c,key,idx,pos[h],y,sz,mode,True,False,0,.89)
   y+=sz
  if n==1:
   legend(c,y+8.2,[(HEART[i],a)for i,a in enumerate(NAMES)],pt=7.95,sep=16)
   y+=foot
  if n<2:y+=groupgap
 assert abs(y-H)<.01
 finish(c)
def merge(name,previous,addon):
 prev=PdfReader(str(previous));new=PdfReader(str(OUT/(addon+'.pdf')))
 a,b=prev.pages[0],new.pages[0]
 w,h=float(a.mediabox.width),float(a.mediabox.height)
 W,H=float(b.mediabox.width),float(b.mediabox.height)
 assert abs(w-W)<.05
 writer=PdfWriter()
 p=writer.add_blank_page(width=W,height=h+H+4)
 p.merge_transformed_page(a,Transformation().translate(tx=-float(a.mediabox.left),ty=H+4-float(a.mediabox.bottom)))
 p.merge_page(b)
 with (OUT/(name+'.pdf')).open('wb')as f:writer.write(f)
def sequence(name='site_b',combined='recovery',mode='close'):
 w=256.;gap=1.5;size=(w-gap*4-4)/6
 top=13;H=top+size+12
 c=make(name,w,H)
 text(c,w/2,5.7,'(c)  LoRA expansion at site B',8.2)
 for k in range(6):
  x=k*(size+gap)+(4-gap if k else 0)
  idx='reference'if not k else f'sam_{k+1}'
  tile(c,'F',idx,x,top,size,mode,False,True,0,.88)
  text(c,x+size/2,top+size+6.3,'Reference' if k==0 else 'Stage '+str(k+1),7.4,limit=size)
 finish(c)
 if 'ORIGINAL' in globals() and ORIGINAL and ORIGINAL.is_file():merge(combined,ORIGINAL,name)
def error_sequence(name='errorstrip',combined='errors'):
 w=256.;gap=1.5;size=(w-gap*4-4)/6
 top=13;H=top+size+24
 c=make(name,w,H)
 text(c,w/2,5.7,'(c)  LoRA expansion at site B',8.2)
 for k in range(6):
  x=k*(size+gap)+(4-gap if k else 0)
  idx='reference'if not k else f'sam_{k+1}'
  if k:
   a=data['F']['reference']==1;b=data['F'][idx]==1
   data['F'][idx+'_errors']=np.where(a&b,1,np.where(a,2,np.where(b,3,0)))
   idx+='_errors'
  tile(c,'F',idx,x,top,size,'close',False,False,2,.80)
  text(c,x+size/2,top+size+6.3,'Reference' if k==0 else 'Stage '+str(k+1),7.4,limit=size)
 legend(c,H-5.6,list(zip(CODES,['Overlap','Missed','False positive'])),7.3,14)
 finish(c)
 if 'ORIGINAL' in globals() and ORIGINAL and ORIGINAL.is_file():merge(combined,ORIGINAL,name)

def validate_display():
 report={}
 for name in rows:
  pack=data[name]
  report[name]={}
  for mode in ('fit','close','all'):
   for setting in ['main','final']:
    whole=setting=='final'
    if whole and name=='F' or not whole and name in ['CL','CV','O2','O4']:continue
    mapped=rows[name]['extra' if whole else 'groups']
    x0,y0,w=viewport(name,mode,whole)
    stats={}
    for idx in ['reference']+[f'{k}_{t}'for k,t in mapped]:
     a=np.isin(pack[idx],list(labelset(name,whole)))
     missing=int(a.sum()-a[y0:y0+w,x0:x0+w].sum())
     if mode in ['fit','all'] or idx=='reference' or name=='F':assert missing==0
     stats[idx]=missing
    report[name][setting+'_'+mode]=stats
 return report
if __name__=='__main__':
 test=validate_display()
 print('Reference and context coverage verified for',len(test),'planes')
 comparison('acquisition_final','fit')
 comparison('acquisition_final_detail','close')
 comparison('acquisition_final_full','all')
 supplement('final_comparisons','fit')
 sequence('site_b_contours','recovery_contours')
 error_sequence('site_b_errors','recovery_site_b')
