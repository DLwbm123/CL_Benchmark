"""Local comparison input only, selected by training path before inspecting scores."""
from pathlib import Path as P
import os,re,json,statistics as st,math
from ast import literal_eval
from mapping import PAPER
def extract(path,method,slot):
    s=path.read_text(errors='replace')
    head='\n'.join(s.splitlines()[:4])
    def v(key):
        m=re.search(r'(?<!\w)'+key+r'=([^,)]+)',head)
        return m[1].strip(" '\"") if m else ''
    if v('name')!=slot or v('model')!=method or v('n_epochs')!='150' or v('baseline_size')!='mid':return
    if v('order') not in ('None',''):return
    if not v('pretrain').rstrip('/').endswith('/'.join(('seq-mmwhs',method,slot))):return
    t=re.findall(r'^\s*Results:\s*(\[\[.*?\]\])\s*$',s,re.M)
    if not t:return
    d=literal_eval(t[-1])
    if len(d)!=3 or any(len(x)!=3 or not all(0<=i<=1.000001 for i in x) for x in d):return
    w=re.findall(r'^\s*Dice for WHS:\s*([-+0-9.eE]+)\s*$',s,re.M)
    if not v('seed').isdigit():return
    return {'header_seed':int(v('seed')),'A':100*st.mean(d[2]),'WCD':100*float(w[-1]) if w else None,
            'val_pattern':all(abs(d[i][j]-[0,.330286029660472,.3327776943923935][j])<1e-7 for i,j in [(0,1),(0,2),(1,2)])}
def main():
    root=P(os.environ['ROOT_PATH']).parent/'results'/'seq-mmwhs'
    out={}
    for g in PAPER:
        method=g.removesuffix('_ml')
        folder=root/method
        found=[]
        for i in range(1,6):
            slot=('ml-' if g.endswith('_ml') else '')+f'{i:03d}'
            rows=[x for p in sorted(folder.glob('test_'+slot+'_*.log')) if (x:=extract(p,method,slot))]
            aligned=[x for x in rows if x['header_seed']==i]
            item=(aligned or rows or [{}])[-1]
            found.append(dict(slot=slot,n=len(rows),aligned=len(aligned),**item))
        out[g]=found
    P('state/old_by_path.json').write_text(json.dumps(out,allow_nan=False)+'\n')
    for k,v in out.items():
        print(k,sum(x['aligned']>0 for x in v),sum('A' in x for x in v),sum(x.get('val_pattern',False) for x in v),
              round(st.mean(x['A'] for x in v),3) if all('A' in x for x in v) else '')
if __name__=='__main__':main()
