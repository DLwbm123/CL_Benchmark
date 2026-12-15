"""Index-based implementation of the replay RNG in the matched SAM stream."""
import numpy as np
import torch

class Bank:
    def __init__(self,seed,state=None):
        self.rng=np.random.default_rng(20000+seed)
        self.keys=[];self.seen=0;self.used=set()
        self.x=self.y=None
        if state is not None:
            self.rng.bit_generator.state=state['rng']
            self.seen=state['seen']
            self.keys=state['keys']
            self.used=set(state['used'])
            self.x=state['x'].cuda()
            self.y=state['y'].cuda().long()
            assert self.x.shape==(32,1,256,256) and self.y.shape==(32,256,256)

    def begin(self,x,y):
        self.refs=list(range(-len(self.keys),0))
        self.draws=self.old=0
        if self.x is None:return x,y
        return torch.cat([x,self.x],0),torch.cat([y,self.y],0)

    def extend(self,current,j):
        indices=list(current)
        if j:
            assert len(self.keys)==32
            for k in self.rng.choice(len(self.keys),size=8,replace=False):
                indices.append(self.refs[k])
                self.draws+=1
                if self.keys[k][0]<j:
                    self.used.add(self.keys[k])
                    self.old+=1
        for ix in current:
            slot=int(self.rng.integers(self.seen+1))
            self.seen+=1
            if self.seen<=32:
                self.keys.append((j,ix));self.refs.append(ix)
            elif slot<32:
                self.keys[slot]=(j,ix);self.refs[slot]=ix
        return indices

    def origins(self,j):
        return [sum(int(s==k) for s,ix in self.used) for k in range(j+1)]

    def finish(self,x,y):
        return dict(keys=self.keys,seen=self.seen,used=sorted(self.used),rng=self.rng.bit_generator.state,
                    x=x[self.refs].cpu(),y=y[self.refs].byte().cpu())
