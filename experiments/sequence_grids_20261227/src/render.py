"""Render the complete masks at the same magnification and projection."""
from surfaces import *
import ctypes as ct
t=ct.CDLL(str((P('tmp')/('libview.dylib' if sys.platform=='darwin' else 'libview.so')).resolve()))
t.draw.argtypes=[ct.c_int]*3+[ct.c_void_p]*6;t.draw.restype=None
t.light.argtypes=[ct.c_int,ct.c_float,ct.c_int]+[ct.c_void_p]*5;t.light.restype=None
def rgb(x):return list(bytes.fromhex(x[1:]))
pal=np.array([rgb(c)for c in COLORS],dtype=np.float32)
@lru_cache(None)
def load(k):
 out=[]
 for tag in range(1,8):
  p=folder/'meshes'/(k+'_'+str(tag)+'.npz')
  if not p.exists():continue
  with np.load(p)as a:out.append((tag,a['v'],a['n'],a['f']))
 return out
def camera(az,el):
 a,b=map(math.radians,[az,el])
 rc=np.array([math.cos(a),math.sin(a),0.])
 ray=np.array([math.sin(a)*math.cos(b),-math.cos(a)*math.cos(b),math.sin(b)])
 down=np.cross(rc,ray)
 return np.stack([rc,down,ray],axis=1).astype('f')
def bbox(R,keys=KEYS):
 lo=np.array([1e6]*2);hi=-lo
 for k in keys:
  for tag,v,n,f in load(k):
   u=np.einsum('ij,jk->ik',v,R[:,:2],optimize=False);assert np.isfinite(u).all();lo=np.minimum(lo,u.min(0));hi=np.maximum(hi,u.max(0))
 return (lo+hi)/2,float(max(hi-lo))*1.035
def render(k,R,box,w=768,N=52):
 mid,edge=box
 scale=(w-2)/edge
 g=np.zeros((w,w,3),'f')
 z=np.full((w,w),-1000,'f')
 ids=np.zeros((w,w),'i')
 buf=np.empty((w,w,3),np.uint8)
 for tag,v,n,f in load(k):
  p=np.ascontiguousarray(np.einsum('ij,jk->ik',v,R,optimize=False),'f')
  ns=np.ascontiguousarray(np.einsum('ij,jk->ik',n,R,optimize=False),'f')
  assert np.isfinite(p).all() and np.isfinite(ns).all() and abs(ns).max()<1.0001
  p[:,:2]=(p[:,:2]-mid)*scale+(w-1)*.5
  assert p[:,:2].min()>=0 and p[:,:2].max()<w
  t.draw(w,len(f),tag,*[x.ctypes.data for x in (p,ns,f,z,g,ids)])
 t.light(w,scale,N,*[x.ctypes.data for x in (z,g,ids,pal,buf)])
 return Image.fromarray(buf)
def examples():
 angles=[(-32,11),(0,9),(32,15),(60,15),(-130,4),(182,8)]
 keys=['reference','sgd','gem','dan','mib','joint']
 width=202
 view=Image.new('RGB',(width*len(keys),width*len(angles)),'white')
 for j,p in enumerate(angles):
  R=camera(*p);box=bbox(R)
  print(p,box)
  for m,k in enumerate(keys):
   im=render(k,R,box,540,26).resize((width,width),Image.Resampling.LANCZOS)
   view.paste(im,(m*width,j*width))
 view.save('views/angles.png')
def draw(p,tag,scale=1):
 R=camera(*p);box=bbox(R)
 store=folder/tag;store.mkdir(exist_ok=True)
 for k in KEYS:
  frame=render(k,R,box,1536*scale,72)
  frame.resize((810*scale,)*2,Image.Resampling.LANCZOS).save(store/(k+'.png'))
 (store/'view.json').write_text(json.dumps(dict(az=p[0],el=p[1],center=box[0].tolist(),span=box[1])))
if __name__=='__main__':examples()
