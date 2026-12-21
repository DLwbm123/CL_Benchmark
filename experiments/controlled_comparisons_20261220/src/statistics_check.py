"""Validation only. Hold all weights, inputs and forward batch sizes fixed."""
import os, time, json, statistics
from pathlib import Path as P
import torch
import numpy as np
from worker import data_for_eval,means
from engine import prepare_net,counts_binary,case_counts,init,read,save,finite,log,peak
def mode(net,current):
    net.eval()
    for layer in net.modules():
        if isinstance(layer,torch.nn.BatchNorm2d):
            layer.training=current
            layer.track_running_stats=not current
    assert not any(t.training and not isinstance(t,torch.nn.BatchNorm2d)for t in net.modules())
def validate_buffers(net,reference):
    for key,value in net.named_buffers():assert torch.equal(reference[key],value),key
class Forward:
    def __init__(self,net,input):
        self.net=net
        self.buf=input.clone()
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):self.pass_once()
        torch.cuda.current_stream().wait_stream(s)
        initial=self.pred.clone()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):self.pass_once()
        self.graph.replay()
        assert torch.equal(initial,self.pred) and self.ok
    def pass_once(self):
        z=self.net(self.buf)
        self.pred=z.argmax(1).to(torch.uint8)
        self.ok=torch.isfinite(z).all()
    def score(self,x,y,ends):
        out=torch.empty_like(y,dtype=torch.uint8)
        good=torch.ones((),dtype=torch.bool,device=x.device)
        for i in range(len(x)):
            self.buf.copy_(x[i:i+1])
            self.graph.replay()
            out[i].copy_(self.pred[0])
            good.logical_and_(self.ok)
        assert good
        return case_counts(counts_binary(out,y),ends)
@torch.inference_mode()
def evaluate(key,seed,value):
    net=prepare_net(seed).eval().requires_grad_(False)
    ds=data_for_eval(key,seed,'val',6)
    assert [len(e) for x,y,e in ds]==[2,2,4,2,4,3]
    assert sum(len(x) for x,y,e in ds)==591
    stages=[]
    for t in range(6):
        label=f'{key}_{seed}_shared' if not t else f'{key}_{seed}_{value:g}'
        path=P('weights')/f'{label}_{t}.pt'
        weights=torch.load(path,map_location='cpu',weights_only=True)
        net.load_state_dict(weights,strict=True)
        finite(net)
        assert int(net.bn1.num_batches_tracked)==[5700,8850,15450,18600,29550,42750][t]
        buffers={k:v.clone()for k,v in net.named_buffers()}
        ix=[t] if t<4 else list(range(t+1))
        scores={'stage':t+1,'sites':[i+1 for i in ix]}
        for flag,name in [(False,'frozen'),(True,'slice')]:
            mode(net,flag)
            pred=Forward(net,ds[ix[0]][0][:1])
            vals=[pred.score(*ds[j])for j in ix]
            scores[name]=means(vals)
            validate_buffers(net,buffers)
            del pred
        mode(net,False)
        stages.append(scores)
        log(key=key,seed=seed,stage=t+1,peak_mib=peak())
    metrics={}
    for k in ['frozen','slice']:
        c=[s[k][-1] for s in stages]
        b=statistics.mean(stages[4][k])
        f=statistics.mean(stages[5][k][:5])
        metrics[k]=dict(acquisition=statistics.mean(c),final=statistics.mean(stages[5][k]),
            before=b,after=f,last_change=f-b,old_acquisition=statistics.mean(c[:5]))
    metrics['difference']={k:metrics['slice'][k]-v for k,v in metrics['frozen'].items()}
    return dict(method=key,seed=seed,split='val',stages=stages,metrics=metrics)
def main():
    init()
    assert read('state/worker.done')['formal']==10
    choices=read('state/locked.json')
    assert set(choices)=={'ted','cauaug'}
    allrows=[]
    for s in range(1,6):
        for key in ['ted','cauaug']:
            f=P('results')/f'v_{key}_{s}.json'
            if not f.exists():save(f,evaluate(key,s,choices[key]['lambda']))
            r=read(f);assert r['split']=='val' and r['method']==key and r['seed']==s
            allrows.append(r)
    result={}
    for name in choices:
        rows=[v['metrics']for v in allrows if v['method']==name]
        assert len(rows)==5
        report={}
        for m in rows[0]:
            report[m]={}
            for k in rows[0][m]:
                vals=[r[m][k] for r in rows]
                report[m][k]=dict(mean=statistics.mean(vals),sd=statistics.stdev(vals))
        result[name]=report
    save('results/validation_bn.json',dict(summary=result,rows=allrows))
    save('state/check.done',dict(time=time.time(),test=False,weights=60,runs=len(allrows)))
if __name__=='__main__':main()
