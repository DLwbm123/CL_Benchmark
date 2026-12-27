"""Stream anonymous illustration arrays only through a private channel."""
import io,sys,json,zipfile
from pathlib import Path as P
r=json.loads(P('private/selected.json').read_text())
assert len(r)==26
payload=io.BytesIO()
with zipfile.ZipFile(payload,'w',zipfile.ZIP_STORED)as z:
 for n in r:z.write('private/plane-'+n+'.npz','plane-'+n+'.npz')
 z.writestr('rows.json',json.dumps({n:{k:v[k]for k in ('key','group','site','example','labels','methods')} for n,v in r.items()}))
sys.stdout.buffer.write(payload.getvalue())
