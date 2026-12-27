from pathlib import Path as P
import io,sys,json,zipfile
out=io.BytesIO()
with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for n in ['D','C','CV','CL','O1','O2','O3','O4','F']:
  f=P(f'private/plane-{n}.npz');z.write(f,f.name)
 z.writestr('rows.json',json.dumps({k:{a:p[a]for a in ['j','d','groups','extra','labels','seed']} for k,p in json.loads(P('private/sampling.json').read_text()).items()}))
sys.stdout.buffer.write(out.getvalue())
