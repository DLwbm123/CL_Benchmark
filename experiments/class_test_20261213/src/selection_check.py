"""Train-free gradient checks on synthetic tensors. No private scans are read."""
from core import *
from models.gss import Gss
from models.utils.loss import UnbiasedCrossEntropy
import torch.nn.functional as F
def verify_gradients():
    torch.set_num_threads(2)
    seed_all(20261213)
    args=Namespace(model='gss',baseline_size='mid',lr=.008,lr_decay_epoch=80,lr_decay_rate=.5,GPU_ids='0',
                   multihead=False,buffer_size=32,minibatch_size=8,gss_minibatch_size=None,batch_num=1,mib=True)
    m=Gss(SequentialMMWHS.get_backbone(args),F.cross_entropy,args,None)
    x=torch.randn(1,1,32,32)
    base_label=torch.zeros(1,32,32,dtype=torch.long)
    rows=[]
    for t,old,which in [(1,4,1),(2,6,1),(2,6,4)]:
        m.current_task=t
        m.loss=UnbiasedCrossEntropy(old_cl=old,reduction='mean')
        label=base_label.clone();label[:,8:18,10:22]=which
        recent=base_label.clone();recent[:,8:18,10:22]=old
        central=m.get_grads(x,base_label)
        v=m.get_grads(x,label)
        current=m.get_grads(x,recent)
        m.net.eval()
        def replay(y):
            m.opt.zero_grad()
            loss=m.loss_penalty(m(x),y)
            loss.backward()
            return m.net.get_grads().detach().clone()
        b=replay(base_label)
        p=replay(label)
        q=dict(stage=t+1,old_label=which,
               selection_old=float((v-central).norm()),selection_current=float((current-central).norm()),
               replay_old=float((p-b).norm()))
        assert q['selection_old']==0 and q['selection_current']>0 and q['replay_old']>0
        rows.append(q)
    save('state/selection.json',rows)
    print(rows,flush=True)
if __name__=='__main__':verify_gradients()
