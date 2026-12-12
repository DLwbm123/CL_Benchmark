"""Single deadline for all attempts. Launch only assigned workers by standard input."""
import os, subprocess as sp, time, resource, signal, sys
from pathlib import Path as P
here=P.cwd()
ref=P(os.environ['ORIGINAL'])
end=float((ref/'start').read_text())+23*3600
def allocated():
    total=0
    for root in (here,ref):
        for p in root.rglob('*'):
            try: total+=p.stat().st_blocks*512
            except FileNotFoundError: pass
    return total
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_FSIZE,(32*1024**2,32*1024**2))
step=os.environ['STEP']
assert step in ('valid','compact','final')
target=here/step
target.mkdir(exist_ok=True)
tag=os.environ.get('ATTEMPT','a')
def name(s):return target/(tag+s)
def space():
    if time.time()>=end or allocated()>5e9:raise RuntimeError('time or space')
space()
with name('.pid').open('x') as f:f.write(str(os.getpid()))
def halt(signum,frame):
    raise RuntimeError('controller signal')
signal.signal(signal.SIGTERM,halt)
children=[]
rc=1
try:
    for gpu in ('6','7'):
        free=int(sp.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits']))
        assert free>=22000,(gpu,free)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)
        with open('execute.py','rb') as src, name(gpu+'.log').open('ab') as f:
            child=sp.Popen(['python','-'],stdin=src,stdout=f,stderr=sp.STDOUT,env=env,start_new_session=True)
        print(time.time(),gpu,child.pid,free,flush=True)
        children.append(child)
    while any(p.poll() is None for p in children):
        space()
        time.sleep(2)
    codes=[p.wait() for p in children]
    print(time.time(),codes,allocated(),flush=True)
    rc=int(any(codes))
finally:
    for child in children:
        if child.poll() is None:os.killpg(child.pid,signal.SIGKILL)
    name('.exit').write_text(str(rc))
sys.exit(rc)
