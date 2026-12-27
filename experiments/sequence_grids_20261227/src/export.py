"""Save one GLB 2.0 scene per segmentation. Each observed label is an independent mesh."""
from surfaces import *
import struct,zipfile
def linear(h):
 v=[x/255 for x in bytes.fromhex(h[1:])]
 return [x/12.92 if x<=.04045 else ((x+.055)/1.055)**2.4 for x in v]+[1.]
def object_bytes(i,k,counts):
 meta={'asset':{'version':'2.0','generator':'Label surfaces'},'scene':0,'scenes':[{'name':NAMES[i],'nodes':[]}],
 'nodes':[],'meshes':[],'accessors':[],'bufferViews':[],'buffers':[],'materials':[]}
 data=bytearray()
 def add(arr,tri=False):
  while len(data)%4:data.extend(b'\0')
  idx=len(meta['bufferViews'])
  meta['bufferViews'].append(dict(buffer=0,byteOffset=len(data),byteLength=arr.nbytes,target=34963 if tri else 34962))
  ac=dict(bufferView=idx,byteOffset=0,componentType=5125 if tri else 5126,count=arr.size if tri else arr.shape[0],type='SCALAR' if tri else 'VEC3')
  if not tri:ac.update(min=arr.min(0).tolist(),max=arr.max(0).tolist())
  meta['accessors'].append(ac);data.extend(arr.tobytes());return idx
 for ix,(tag,nv,nf) in enumerate(counts):
  with np.load(folder/'meshes'/f'{k}_{tag}.npz')as a:
   p=a['v'][:,[0,2,1]].copy();p[:,2]*=-1
   n=a['n'][:,[0,2,1]].copy();n[:,2]*=-1
   f=a['f']
   assert p.shape==n.shape==(nv,3) and f.shape==(nf,3) and f.min()>=0 and f.max()<nv
   assert np.allclose(np.linalg.norm(n,axis=1),1.,atol=.0001)
   name=STRUCT[tag-1]
   meta['nodes'].append(dict(name=name,mesh=ix))
   meta['scenes'][0]['nodes'].append(ix)
   meta['materials'].append(dict(name=name,doubleSided=True,pbrMetallicRoughness=dict(baseColorFactor=linear(COLORS[tag-1]),metallicFactor=0.,roughnessFactor=.67)))
   ids=add(np.ascontiguousarray(p*.001,dtype='<f4'))
   norms=add(np.ascontiguousarray(n,dtype='<f4'))
   inds=add(np.ascontiguousarray(f,dtype='<u4'),True)
   meta['meshes'].append(dict(name=name,primitives=[dict(attributes=dict(POSITION=ids,NORMAL=norms),indices=inds,material=ix,mode=4)]))
 meta['buffers'].append(dict(byteLength=len(data)))
 js=json.dumps(meta,separators=(',',':'),allow_nan=False).encode('utf8')
 js+=b' '*((-len(js))%4)
 assert len(data)%4==0
 header=struct.pack('<4sII',b'glTF',2,28+len(js)+len(data))
 raw=header+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(data),b'BIN\0')+bytes(data)
 return raw
def make():
 records=json.loads((folder/'meshes.json').read_text())
 out=folder/'glb';out.mkdir(exist_ok=True)
 for i,k in enumerate(KEYS):
  raw=object_bytes(i,k,records[k])
  magic,ver,sz,ln,ty=struct.unpack_from('<4sIII4s',raw)
  assert magic==b'glTF' and ver==2 and sz==len(raw) and ty==b'JSON'
  obj=json.loads(raw[20:20+ln])
  assert len(obj['meshes'])==len(records[k]) and obj['buffers'][0]['byteLength']==len(raw)-28-ln
  (out/f'{k}.glb').write_bytes(raw)
 print('count',len(records),'faces',sum(row[2]for k in records.values()for row in k))
if __name__=='__main__':make()
