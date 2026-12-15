"""Single device offline worker guard with an immutable shared clock and hard limits."""
import os,sys,json,time,signal,subprocess as sp,resource,shutil,fcntl
from pathlib import Path as P
home=P.cwd()
def put(path,value):
    p=P(path);tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(value,allow_nan=False)+'\n')
    tmp.replace(p)
def space():
    return int(sp.check_output(['du','-s','-B1','.'],text=True).split()[0])
def free():
    line=sp.check_output(['nvidia-smi','-i',os.environ['DEVICE_UUID'],'--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True,timeout=10)
    k,avail=map(int,line.split(','))
    assert k==int(os.environ['DEVICE_INDEX'])
    return avail
def halt(c):
    if c.poll() is not None:return
    for sig,sec in [(signal.SIGTERM,8),(signal.SIGKILL,5)]:
        try:os.killpg(c.pid,sig);c.wait(timeout=sec);return
        except sp.TimeoutExpired:pass
        except ProcessLookupError:return
os.umask(0o077)
lk=open('state/lock','a')
fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_FSIZE,(256*2**20,256*2**20))
runid=os.environ['RUN_NO']
clock=P('state/start.json')
if not clock.exists():put(clock,dict(time=time.time(),uuid=os.environ['DEVICE_UUID'],device=int(os.environ['DEVICE_INDEX'])))
record=json.loads(clock.read_text())
assert record['uuid']==os.environ['DEVICE_UUID']==os.environ['CUDA_VISIBLE_DEVICES']
t0=record['time'];end=t0+22.75*3600
assert (home/'state/storage.json').exists()
def log(status,**extra):
    obj=dict(time=time.time(),status=status,pid=os.getpid(),start=t0,deadline=end,run=runid,device=record['device'],**extra)
    put('state/control_'+runid+'.json',obj);print(json.dumps(obj),flush=True)
def interruption(signum,frame):raise RuntimeError('interrupted')
signal.signal(signal.SIGTERM,interruption)
signal.signal(signal.SIGINT,interruption)
def job(part,source,minimum):
    while free()<minimum:
        log('waiting',part=part,used=space())
        if time.time()+100>end:raise TimeoutError
        time.sleep(45)
    available=free()
    total=space()
    assert available>=minimum and time.time()<end-65 and total<33_500_000_000 and shutil.disk_usage(home).free>15_000_000_000
    env=dict(os.environ,STOP_AT=str(end-65),SLOT=part)
    with open('src/'+source+'.py','rb')as instr,open('logs/'+runid+'_'+part+'.log','xb')as out:
        # The second timeout applies to the child even if the parent is lost.
        cmd=['timeout','--signal=TERM','--kill-after=12s',str(int(end-time.time()-40))+'s','python','-B','-u','-']
        c=sp.Popen(cmd,stdin=instr,stdout=out,stderr=sp.STDOUT,env=env,start_new_session=True)
        try:
            log('running',part=part,child=c.pid,used=total,free_mib=available)
            while c.poll() is None:
                try:c.wait(timeout=16)
                except sp.TimeoutExpired:pass
                total=space()
                if total>33_500_000_000 or shutil.disk_usage(home).free<15_000_000_000 or time.time()>end-55:raise RuntimeError('budget stop')
                if c.poll() is None:put('state/active.json',dict(time=time.time(),part=part,child=c.pid,used=total))
            log('finished',part=part,code=c.returncode,used=total)
            if c.returncode:raise RuntimeError('stage failed '+str(c.returncode))
        finally:halt(c)
try:
    for block in os.environ['PLAN'].split(','):
        file,minimum={'00':('qualify',14500),'01':('train',16900),'02':('evaluate',14700),'03':('reduce',1200)}[block]
        job(block,file,minimum)
    log('complete',used=space())
except BaseException as e:
    log('failed',error=repr(e),used=space());raise
