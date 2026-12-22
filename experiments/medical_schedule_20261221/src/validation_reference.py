"""Post-lock comparison on validation cases only. Does not alter the screening or test protocol."""
from assessment import *
def main():
    init()
    torch.cuda.set_per_process_memory_fraction(.16)
    torch.use_deterministic_algorithms(True)
    locked=read('state/locked.json')
    assert locked['finalized'] and len(locked['selected'])==2
    out=[]
    for key in ['ted','cauaug']:
        cls=(ted_components(paths/'20261109_ted_source/TED_DCMIS')[0] if key=='ted'
             else cauaug_components(paths/'20261109_focus_cauaug/CauAug_DCMIS')[0])
        data=evaluation_data(key,'val',True,seed=17,mode='hold')
        net=cls((1,256,256),2).cuda().to(memory_format=torch.channels_last)
        assert sum(x.numel() for x in net.parameters())==2313906
        assert not any(isinstance(x,nn.modules.dropout._DropoutNd) and x.p>0 for x in net.modules())
        runner=None
        prior=read('private/%s_17_%s.val.json'%(key,locked['selected'][key]['id']))['slice'][-1]
        for seed in [41,43,47,53,59]:
            parent=(source/(key+'_author50') if seed<47 else e/'20261110_unet5_window'/(key+'_author_add3'))
            weights=torch.load(parent/('%s_s%d_stage6.pt'%(key,seed)),weights_only=True,map_location='cpu')
            assert weights['completed_site']==6 and weights['protocol']['backbone']=='author'
            net.load_state_dict(weights['model'],strict=True)
            finite(net)
            if runner is None:runner=Slice(net,data[0][0])
            counts=measure(net,data,'slice',runner)
            assert [[v[2:] for v in s] for s in counts]==[[v[2:] for v in s] for s in prior]
            save('private/%s_%s.validation_unet.json'%(key,seed),counts)
            val=float(np.mean(means(counts)))
            out.append(dict(method=key,seed=seed,backbone='U-Net',patients=11,final=val))
            log(method=key,seed=seed,final=val,peak_mib=peak())
        del runner,net,data
        gc.collect();torch.cuda.empty_cache()
    assert len(out)==10
    save('results/unet_validation.json',out)
    save_complete('part2',models=10,patients=11)
if __name__=='__main__':main()
