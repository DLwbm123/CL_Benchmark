"""Task-specific historical endpoint for the corrected Class-CL runs, separate from WCD."""
from common import *
from argparse import Namespace
from ast import literal_eval
from datasets.seq_mmwhs import SequentialMMWHS
import re
init()
# The task-specific test masks are local class numbers, unlike the shifted training labels.
shift=[0,3,5];limit=[4,6,8]
payload=[load('class',j,'test') for j in range(3)]
assert [(len(x),len(ends)) for x,y,ends in payload]==[(900,9)]*3
assert [int(y.max()) for x,y,ends in payload]==[3,2,2]
args=Namespace(model='lwf',multihead=False,baseline_size='mid')
def ref_matrix():
    folder=old/'seq-mmwhs'/'lwf'
    for file in sorted(folder.glob('test_005_2*.log'),reverse=True):
        text=file.read_text(errors='ignore')
        if not all(z in text[:1500] for z in ['seed=5,','n_epochs=150','seq-mmwhs/lwf/005']):continue
        result=re.findall(r'^\s*Results:\s*(\[\[.*\]\])\s*$',text,re.M)
        if result:
            a=literal_eval(result[-1])
            if len(a)==3 and all(len(z)==3 for z in a):return a
    raise RuntimeError('No reference')
@torch.inference_mode()
def readout(net,task,check=False):
    x,y,ends=payload[task];rows=[]
    for l in range(0,len(x),12):
        z=net(x[l:l+12].cuda(),task)
        assert z.shape[1]==8 and torch.isfinite(z).all()
        label=y[l:l+12].cuda()
        # This implements the original output mask followed by subtraction and clamping.
        pred=(z[:,:limit[task]].argmax(1)-shift[task]).clamp_min(0)
        z[:,limit[task]:]=-torch.inf
        assert torch.equal(pred,(z.argmax(1)-shift[task]).clamp_min(0))
        matches=[]
        for cls in range(limit[task]-shift[task]):
            p=pred==cls;g=label==cls
            matches.append(torch.stack([(p&g).sum((1,2)),p.sum((1,2)),g.sum((1,2))],1))
        rows.append(torch.stack(matches,1))
    arr=torch.cat(rows).cpu().numpy()
    by_volume=np.stack([arr[l:r].sum(0) for l,r in zip([0]+ends,ends)])
    assert np.all(by_volume[:,:,0]<=by_volume[:,:,1:].min(2))
    score=float(100*np.mean((2*by_volume[:,:,0]+1e-5)/(by_volume[:,:,1:].sum(2)+1e-5)))
    return score
def run(seed,archive=False):
    fix(seed)
    net=SequentialMMWHS.get_backbone(args).cuda().eval()
    result=[]
    for t in range(3):
        checkpoint=(old/'seq-mmwhs'/'lwf'/f'{seed:03d}'/f'T{t}_latest.pth' if t==0 or archive else P('weights')/f'stable_class_{seed}_t{t+1}.pt')
        net.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'),strict=True)
        finite(net)
        result.append([readout(net,j) for j in range(t+1)])
    log(confirmed=seed,reference=archive,peak=peak())
    return result
assert all(read('state/stable_class_'+str(i)+'.json')['completed'] for i in range(1,6))
ref=ref_matrix()
past=run(5,True)
gap=max(abs(v-100*ref[t][i]) for t,r in enumerate(past) for i,v in enumerate(r))
log(reproduction=past,expected=[[100*v for v in row[:t+1]] for t,row in enumerate(ref)],gap=gap)
save('state/class_anchor.json',dict(loaded=past,expected=[[100*v for v in row[:t+1]] for t,row in enumerate(ref)],gap=gap))
if gap>.1:
    log(done=False,reason='unresolved_reference')
    if os.environ['STEP']=='read_class:audit':
        # Reproduce the failed provenance gate only. Do not read out the corrected models.
        raise SystemExit(0)
    raise SystemExit(3)
raise RuntimeError('Reference now matches on test. Verify the archive version before proceeding.')
