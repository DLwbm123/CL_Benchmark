"""Read the classifier metadata of the separate medical-method series."""
from core import *
from supplement import where,names

def check():
    torch.set_num_threads(2)
    result=[]
    dictionary=read(e/'20261026/inputs/class_text.json')
    assert dictionary['class_ids']==list(range(1,8))
    assert dictionary['class_names']==['left_ventricular_myocardium','left_atrium','left_ventricle',
        'right_atrium','right_ventricle','ascending_aorta','pulmonary_artery']
    for nm in names:
        for seed in range(1,6):
            prev=None;stages=[]
            for t in range(3):
                q=where(nm,seed)/'checkpoints'/f'T{t}_latest.pth'
                if not q.exists():
                    assert (nm,seed,t)==('lgkd',2,2)
                    continue
                z=torch.load(q,map_location='cpu',weights_only=True)
                cfg=z['config']
                sd=z['model']
                assert cfg['model']==nm and cfg['seed']==seed and cfg['dataset']=='seq-mmwhs'
                assert cfg['n_epochs']==150 and not cfg['multihead']
                raw=int(sd['net.seen_classes'])
                count=raw+int(nm in ('clip_cis','cit'))
                assert count==LIMITS[t],(nm,seed,t,count)
                drift=None
                if 'net.classifier.weight' in sd:
                    W=sd['net.classifier.weight'].flatten(1)
                    assert W.shape[0]==8 and torch.isfinite(W).all()
                    if t:
                        diff=(W[LIMITS[t-1]:count]-prev[LIMITS[t-1]:count]).norm(dim=1)
                        drift=[float(v) for v in diff]
                    prev=W.clone()
                stages.append(dict(stage=t+1,stored=raw,including_bg=count,new_head_l2=drift))
                del z,sd
            a=read(f'private/extra_{nm}_{seed}.json')
            assert len(stages)==sum(v is not None for v in a['stages'])
            final=None
            if a['whole']:
                v=np.asarray(a['whole']['cases'])[:,1:]
                dice=200*v[:,:,0]/v[:,:,1:].sum(2)
                final=dict(dice=[float(dice[:,i:j].mean()) for i,j in [(0,3),(3,5),(5,7)]],
                           nonempty=[int((v[:,i:j,1]>0).sum()) for i,j in [(0,3),(3,5),(5,7)]])
            result.append(dict(method=nm,seed=seed,stages=stages,final=final,lr=cfg['lr'],epochs=cfg['n_epochs'],
                               batch=cfg['batch_size'],incremental_lr=cfg.get(nm+'_incremental_lr')))
    assert sum(len(r['stages']) for r in result)==134
    save('state/classifiers.json',result)
    print('methods',len(names),'records',len(result),'stages',sum(len(r['stages']) for r in result))
    for name in names:
        rows=[x for x in result if x['method']==name and x['final']]
        z=np.array([x['final']['dice'] for x in rows])
        nonempty=np.array([x['final']['nonempty'] for x in rows])
        print(name,len(rows),z.mean(0).round(4).tolist(),nonempty.sum(0).tolist(),
              [np.min(x['stages'][-1]['new_head_l2']).round(4).item() for x in rows if x['stages'][-1]['new_head_l2']])
if __name__=='__main__':check()
