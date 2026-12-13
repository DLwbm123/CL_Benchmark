"""Detached single-device controller. Launch by stdin with the environment described in README."""
import os,sys,signal,time,json,subprocess as sp,resource,fcntl,shutil
from pathlib import Path as P
os.umask(0o077)
work=P.cwd()
lane=os.environ['BLOCK']
assert lane.isdigit() and len(lane)==2
def measure():
    total=0
    for p in work.rglob('*'):
        try: total+=p.lstat().st_blocks*512
        except FileNotFoundError: pass
    return total
def readgpu():
    v=sp.check_output(['nvidia-smi','-i',os.environ['DEVICE_UUID'],'--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True,timeout=15)
    idx,space=map(int,v.strip().split(','))
    assert idx==int(os.environ['DEVICE_INDEX'])
    return space
def atomic(dest,info):
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(info,allow_nan=False)+'\n')
    tmp.replace(dest)
def update(status,**kw):
    data=dict(status=status,pid=os.getpid(),time=time.time(),start=start,deadline=end,device=int(os.environ['DEVICE_INDEX']),used=measure(),**kw)
    atomic(work/'state'/('control_'+lane+'.json'),data)
    return data
for path in ['cache','tmp','logs','state','private','summary','src']:
    q=work/path
    q.mkdir(mode=0o700,exist_ok=True)
    assert q.resolve().parent==work and not q.is_symlink()
lk=open('state/device.lock','a')
fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
timer=P('state/start')
if not timer.exists():timer.write_text(str(time.time()))
start=float(timer.read_text())
end=start+22*3600
assert time.time()<end-90 and os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
assert shutil.disk_usage(work).free>12e9 and measure()<8e9
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_FSIZE,(192*2**20,192*2**20))
def handle(*_):raise SystemExit(96)
signal.signal(signal.SIGTERM,handle);signal.signal(signal.SIGINT,handle)
while readgpu()<int(os.environ.get('REQUIRE_MB','20500')):
    update('waiting')
    if time.time()>end-120:raise SystemExit(93)
    time.sleep(30)
f=work/'src'/(os.environ['ENTRY']+'.py')
assert f.is_file() and f.resolve().parent==work/'src'
with f.open('rb') as inp, open('logs/run_'+lane+'.log','xb') as out:
    p=sp.Popen(['python','-B','-u','-'],stdin=inp,stdout=out,stderr=sp.STDOUT,start_new_session=True)
    rc=None
    try:
        while time.time()<end-35:
            state=update('active',child=p.pid)
            if state['used']>8_000_000_000 or shutil.disk_usage(work).free<5e9:break
            try:rc=p.wait(timeout=15);break
            except sp.TimeoutExpired:pass
    finally:
        if p.poll() is None:
            for sig in (signal.SIGTERM,signal.SIGKILL):
                try:os.killpg(p.pid,sig);p.wait(timeout=8);break
                except sp.TimeoutExpired:pass
                except ProcessLookupError:break
        print(update('complete' if rc==0 else 'stopped',child=p.pid,code=rc),flush=True)
    if rc!=0:raise SystemExit(2)
