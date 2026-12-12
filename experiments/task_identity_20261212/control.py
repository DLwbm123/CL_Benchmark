import sys,time,os,resource,subprocess as sp,signal
from pathlib import Path
here=Path.cwd()
def usage():
    return sum(x.stat().st_blocks*512 for x in here.rglob('*') if x.is_file())
start=Path('start')
if not start.exists():start.write_text(str(time.time()))
end=float(start.read_text())+23*3600
assert time.time()<end and usage()<5e9
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_FSIZE,(32*1024**2,32*1024**2))
mode=os.environ['STEP']
Path(mode+'.pid').write_text(str(os.getpid()))
kids={}
try:
    for gpu in ('6','7'):
        free=int(sp.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits']))
        assert free>22000,(gpu,free)
        with open(mode+'.py','rb') as src,open(mode+gpu+'.log','ab') as log:
            kids[gpu]=sp.Popen(['python','-'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu),stdin=src,stdout=log,stderr=sp.STDOUT)
    print('started',mode,{i:p.pid for i,p in kids.items()},flush=True)
    while any(p.poll() is None for p in kids.values()):
        if time.time()>end or usage()>5e9:raise RuntimeError('budget')
        time.sleep(2)
    rc=[p.wait() for p in kids.values()]
    if mode=='run' and not any(rc):
        exec(compile(Path('summarize.py').read_text(),'summary','exec'),{})
    print('exit',rc,flush=True)
    Path(mode+'.exit').write_text(str(rc))
    sys.exit(int(any(rc)))
finally:
    for p in kids.values():
        if p.poll() is None:p.kill()
