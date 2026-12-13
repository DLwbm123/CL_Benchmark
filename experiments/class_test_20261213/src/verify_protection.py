"""Numerical checks of the additional projections and validation selection on synthetic data."""
from protection import *
from search_spec import OPTIONS,ORDER,LEVELS,OTHER,decide,shortlist
from core import save
def check():
    torch.set_num_threads(2)
    torch.manual_seed(103)
    # Match patch columns from a real stride-2 convolution, then compare to direct SVD.
    cv=torch.nn.Conv2d(2,4,3,2,1,bias=False)
    x=torch.randn(5,2,11,11)
    z=columns(x,cv)
    assert torch.allclose(cv.weight.flatten(1).double()@z,cv(x).permute(1,0,2,3).flatten(1).double(),atol=1e-6)
    gram=scatter(x,cv,False)
    assert np.allclose(gram,(z@z.T).numpy(),atol=1e-9,rtol=0)
    b,d=extend(gram,None,.97,False)
    u,s,_=np.linalg.svd(z.numpy(),full_matrices=False)
    k=int(np.searchsorted(np.cumsum(s**2)/np.sum(s**2),.97,side='left'))+1
    gap=float(np.max(np.abs(b@b.T-u[:,:k]@u[:,:k].T)))
    assert k==d['rank'] and gap<1e-9
    head=torch.nn.Conv2d(32,8,1,bias=False)
    x=torch.randn(5,32,5,5)
    z=columns(x,head).numpy()
    assert np.allclose(scatter(x,head,True),np.cov(z)*(z.shape[1]-1),atol=1e-9,rtol=0)
    controls=[]
    for opt in OPTIONS.values():
        layers=[torch.nn.Parameter(torch.randn(8,32,1,1)) for i in range(opt.features+1)]
        mats=[]
        for i in chosen(opt):
            m=torch.linalg.qr(torch.randn(32,9),mode='reduced')[0]
            mats.append(m@m.T)
        for t in (1,2):
            for p in layers:p.grad=torch.randn_like(p)
            if t==1:layers[-1].grad=layers[-1].grad.to(memory_format=torch.channels_last)
            before=[p.grad.clone().view(8,32) for p in layers]
            info=project(layers,mats,opt.output,t,True)
            for i,layer in enumerate(layers[:-1]):
                assert torch.allclose(layer.grad.view(8,32),before[i]@(torch.eye(32)-mats[i]),atol=2e-6)
            expected=before[-1].clone()
            r=range(1,(4 if t==1 else 6))
            for j in range(8):
                if j in r and opt.output=='freeze_old':expected[j].zero_()
                elif (j in r and opt.output=='old') or opt.output=='all':
                    expected[j]=before[-1][j]@(torch.eye(32)-mats[-1])
            assert torch.allclose(layers[-1].grad.view(8,32),expected,atol=2e-6)
            controls.append(info)
    # The largest synthetic local score violates the new-class guard.
    records={(key,i):dict(A=50.,d33=65.,fg=42.,split='val') for key in OPTIONS for i in [1,2,3]}
    for i in [1,2,3]:
        records['A',i].update(A=80.,d33=55.)
        records['P95',i].update(A=54.)
        records['RBA',i].update(A=56.)
    sel=decide(records,set(OPTIONS))
    assert sel['threshold']=='P95' and sel['best']=='RBA'
    records['RBA',2]['split']='invalid'
    try:decide(records,set(OPTIONS))
    except AssertionError:pass
    else:raise AssertionError('unexpected split accepted')
    out=dict(svd_gap=gap,orthogonality=max(r['feature_error'] for r in controls),
             output=max(r['output_error'] or 0 for r in controls),modes=len(controls),guard=True)
    save('state/protection_checks.json',out)
    print(out)
if __name__=='__main__':check()
