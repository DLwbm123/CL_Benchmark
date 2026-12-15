"""One process group under the single-device budget guard. All entries via stdin."""
import os,sys,subprocess as sp,time
from record import ROOT,STATE,SEEDS,write

def free():
    r=sp.check_output(['nvidia-smi','-i',os.environ['DEVICE_UUID'],'--query-gpu=index,memory.free',
                       '--format=csv,noheader,nounits'],text=True,timeout=15)
    gpu,mem=map(int,r.strip().split(','))
    assert gpu==int(os.environ['DEVICE_INDEX'])==0
    return mem

def main():
    lane=os.environ['BLOCK']
    children={}
    pending=list(SEEDS)
    done={}
    while pending or children:
        for i,p in list(children.items()):
            code=p.poll()
            if code is not None:
                done[i]=code
                del children[i]
                print('finished',i,code,flush=True)
        if pending and free()>=int(os.environ['REQUIRE_MB']):
            i=pending.pop(0)
            env=dict(os.environ,TRIAL=str(i))
            leaf=ROOT/'tmp'/str(i)
            leaf.mkdir(exist_ok=True)
            for k in ('TMPDIR','TEMP','TMP'):env[k]=str(leaf)
            with (ROOT/'src'/'fit.py').open('rb') as inp,(ROOT/'logs'/f'{lane}_{i}.log').open('xb') as out:
                children[i]=sp.Popen(['python','-B','-u','-'],stdin=inp,stdout=out,stderr=sp.STDOUT,env=env)
            print('started',i,children[i].pid,flush=True)
        write(STATE/'workers.json',dict(running={i:p.pid for i,p in children.items()},pending=pending,done=done,time=time.time()))
        if pending or children:time.sleep(4)
    assert set(done)==set(SEEDS) and not any(done.values()),done
    assert all((ROOT/'private'/f'r{i}.json').is_file() for i in SEEDS)
    print('all five runs complete',flush=True)
if __name__=='__main__':main()
