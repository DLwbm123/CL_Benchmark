"""Show the same held-out patients under complementary segmentation metrics."""
import json
from pathlib import Path
from statistics import mean
from html import escape
def generate(root=Path.cwd()):
    data=json.loads((root/'inventory.json').read_text())['retention']
    orig={'pnn':'PNN','mib':'MiB','dan':'DAN','plop':'PLOP','gem_ml':'GEM','fdr_ml':'FDR','er_ml':'ER',
          'der_ml':'DER','derpp_ml':'DER++','agem_ml':'AGEM','sgd':'Non-CL','si':'SI','gss_ml':'GSS','ewc_on':'EWC','gpm':'GPM'}
    more={'extra_'+k:v for k,v in [('cit','CIT'),('clip_cis','CLIP-CIS'),('conuseg','ConUSEG'),('ewf','EWF'),
           ('ldka','LDKA'),('lgkd','LGKD'),('nest','NeST'),('pcdd','PCDD'),('rebac','ReBac')]}
    groups=[('Original checkpoints with five valid seeds',orig),('Supplementary methods',more),
            ('Separate diagnostics',{'lwf_repaired':'LwF (repaired)','dan_matched':'DAN (matched)'})]
    pp=root/'pairs.json'
    if pp.exists():
        paired=json.loads(pp.read_text())['scores']
        for arm in ('ce','uce'):
            data[arm]=paired[arm]['diagnosis']
        groups.append(('Paired GPM retraining',{'ce':'GPM + CE','uce':'GPM + UCE'}))
    if (root/'heldout.json').is_file() and pp.exists():
        held=json.loads((root/'heldout.json').read_text())['scores']
        labels={}
        for k,z in held.items():
            if k=='F':
                assert z['runs']==paired['uce']['runs']
                continue
            item='scope_'+k
            labels[item]='GPM '+k
            rows=z['runs']
            def mu(name):return mean(r['metrics'][name] for r in rows)
            data[item]=dict(whole_fg=z['whole_fg'],n=len(rows),whole_old=mu('old'),whole_new=mu('new'),
                            topline=mu('foreground'),wcd=mu('WCD'),per_seed=[[v for l in r['d'] for v in l] for r in rows])
        groups.append(('GPM scopes and validation choices   /   F reuses the UCE run above',labels))
    ink='#142f43';gray='#496578';line='#d6e2e5';up='#006d5e'
    palette=['#fff0e4','#f8f6f2','#d4e9ed','#90c9c9','#429892','#157873','#005a56']
    def cell(value):
        level=next((i for i,t in enumerate((1,15,30,45,60,75)) if value<t),6)
        return palette[level],('#ffffff' if level>=5 else ink)
    def ad(q):return mean(mean(x[3:]) for x in q['per_seed'])
    H=153+sum(34+len(g)*28 for _,g in groups)+100
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{H}" viewBox="0 0 1120 {H}" role="img" aria-labelledby="t d">',
      '<title id="t">Old and new classes on the whole-heart test set</title>',
      '<desc id="d">Each colored cell is the final whole-volume foreground Dice for one structure. The last columns report the aggregate foreground, local and slice-based scores separately.</desc>',
      '<g font-family="Arial, Helvetica, sans-serif">']
    def rect(x,y,w,h,c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')
    def txt(x,y,v,size=14,color=ink,bold=False,anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(v))}</text>')
    rect(0,0,1120,H,'white')
    txt(26,28,'CLASS-CL     /     MMWHS CT     /     FINAL STAGE     ·     9 TEST PATIENTS',13,up,True)
    txt(26,66,'Whole-heart Dice by structure after task 3',28,ink,True)
    for i,t in enumerate(('<1','1–<15','15–<30','30–<45','45–<60','60–<75','75+')):
        rect(680+i*59,37,57,26,palette[i]);txt(708+i*59,55,t,12,'white' if i>=5 else ink,True,'middle')
    txt(26,93,'Whole-volume foreground Dice by structure, with task-conditioned A-Dice and slice-level WCD for comparison. All scores are percentages.',14,gray)
    xvals=[211+70*i+(11 if i>=5 else 0) for i in range(7)]
    for x,w,group in [(177,347,'First five classes'),(538,137,'Last two'),(689,185,'Volume foreground'),(885,206,'Benchmark metrics')]:
        rect(x,120,w,2,line)
        txt(x+w/2,114,group,12,gray,True,'middle')
    for x,t in zip(xvals+ [718,782,847,934,1042],['MYO','LA','LV','RA','RV','AO','PA','Old','New','All 7','A-Dice','WCD']):
        txt(x,141,t,13,gray,True,'middle')
    txt(26,141,'Method',13,gray,True)
    txt(154,141,'n',13,gray,True,'middle')
    y=151
    for title,g in groups:
        rect(20,y,1080,27,'#ebf1f4');txt(27,y+18,title,14,ink,True)
        y+=32
        items=list(g.items())
        if g is orig:items.sort(key=lambda x:-ad(data[x[0]]))
        for key,title in items:
            z=data[key]
            assert len(z['whole_fg'])==7
            txt(27,y+17,title,14,ink,True)
            txt(154,y+17,z['n'],14,gray,False,'middle')
            for x,n in zip(xvals,z['whole_fg']):
                color,fg=cell(n)
                rect(x-33.5,y,67,25,color)
                txt(x,y+17,f'{n:.1f}',14,fg,False,'middle')
            for x,n in zip((718,782,847,934,1042),(z['whole_old'],z['whole_new'],z['topline'],ad(z),z['wcd'])):
                txt(x,y+17,f'{n:.2f}',14,ink,x in (847,934),'middle')
            rect(688,y+25,406,1,line)
            y+=28
        y+=2
    rect(24,y+10,1072,1,line)
    txt(26,y+34,'Old and new scores average the first five and last two structures. Empty slices contribute to WCD. Only the original block is ranked here.',14,gray)
    txt(26,y+56,'n counts trained seeds with valid final checkpoints. Colored cells are rounded to one decimal place. Exact zeros are checked separately.',14,gray)
    txt(26,y+78,'LA and LV follow the label generator. DAN (matched) uses the feature controller associated with each output head.',14,gray)
    svg+=['</g>','</svg>']
    (root/'retention.svg').write_text('\n'.join(svg)+'\n')
if __name__=='__main__':generate()
