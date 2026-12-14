"""Read only train examples. Resolve numerical differences before fitting any model."""
import learn
from torch.nn import functional as F
from learn import torch, os, gc, save, load_training, model, Updater, order, batch, check_counter

# The diagnostic preceded the production loss refactor. Keep its original dense CE explicitly.
def objective(net,x,y):
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        logits=net(x)
    return F.cross_entropy(logits.float().contiguous(),y)

def track(x,y,mode,graph):
    torch.use_deterministic_algorithms(mode)
    a=model(1); step=Updater(a,.008)
    ids=order(1,1).cuda()
    for idx in ids[:48].split(8):
        step.update(*batch(x,y,idx))
    b=model(1);b.load_state_dict(a.state_dict(),strict=True)
    opt=torch.optim.SGD(b.parameters(),lr=.008)
    note=[]
    for j,idx in enumerate((ids[48:56],ids[56:64],ids[-4:],ids[64:72])):
        xx,yy=batch(x,y,idx)
        opt.zero_grad(set_to_none=True);z=objective(b,xx,yy);z.backward();opt.step()
        q=(step.update if graph else step.step)(xx,yy)
        rows={k:float((u-b.state_dict()[k]).abs().max()) for k,u in a.state_dict().items()}
        top=max(rows,key=rows.get)
        note.append(dict(step=j+1,param=max(v for k,v in rows.items() if k.endswith('weight') or k.endswith('bias')),
            state=rows[top],loss=abs(z.item()-q.item()),maximum_at=top))
    check_counter(a,10);check_counter(b,10)
    step.close()
    return note
def run_checks():
    assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.35)
    torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    x,y=load_training()
    results=[]
    for mode,graph in [(False,False),(False,True),(True,False),(True,True)]:
        try:
            note=track(x,y,mode,graph)
            results.append(dict(deterministic=mode,graph=graph,steps=note))
            print(mode,graph,note,flush=True)
        except RuntimeError as e:
            print('mode issue',mode,graph,str(e)[:310],flush=True)
            results.append(dict(deterministic=mode,graph=graph,error=str(e)[:310]))
        gc.collect();torch.cuda.empty_cache()
    save('state/crosscheck.json',results)
if __name__=='__main__':
    learn.objective=objective
    run_checks()
