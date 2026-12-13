"""One GPU, one shared wall clock, persistent queue, no external scheduler."""
import sys,os,json,signal,time,resource,fcntl,subprocess as sp,shutil
from pathlib import Path as P
root=P.cwd()
assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
def write(p,d):
    f=p.with_suffix('.tmp')
    f.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False))
    f.replace(p)
def smi():
    line=sp.check_output(['nvidia-smi','-i',os.environ['DEVICE_UUID'],'--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True,timeout=12)
    index,free=map(int,line.strip().split(','))
    if index!=int(os.environ['DEVICE_INDEX']):raise RuntimeError('physical device mismatch')
    return free
def usage():
    return sum(q.stat().st_blocks*512 for q in root.rglob('*') if q.exists() and not q.is_symlink())
def used():
    try: return usage()
    except FileNotFoundError:return usage()
def stop(c):
    if c.poll() is None:
        for sig,delay in [(signal.SIGTERM,8),(signal.SIGKILL,4)]:
            try:os.killpg(c.pid,sig);c.wait(timeout=delay);return
            except sp.TimeoutExpired:pass
            except ProcessLookupError:break
jobs=json.loads(os.environ['STAGES'])
lane={'clinical':'lock','diagnose':'integrity_lock','repair':'recovery_lock','evaluate':'readout_lock','read_class':'class_lock','class_reference':'class_lock','class_cohort':'class_lock'}.get(jobs[0][1].split(':')[0],'trainlock')
if jobs[0][1]=='train:tail':lane='tail_lock'
lock=open('state/'+lane,'a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
resource.setrlimit(resource.RLIMIT_FSIZE,(256*2**20,256*2**20))
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
clock=P('state/start')
if not clock.exists():clock.write_text(str(time.time()))
start=float(clock.read_text())
end=min(start+23*3600,float(os.environ['END_BY']))
assert 0<end-start<=23*3600
index=os.environ["QUEUE_ID"]
report=P('state')/('control_'+index+'.json')
limits=dict(start=start,end=end,device=int(os.environ['DEVICE_INDEX']),pid=os.getpid())
def event(status,**details):
    obj=dict(limits,status=status,time=time.time(),used=used(),**details)
    write(report,obj);print(json.dumps(obj),flush=True)
def handler(*a):raise SystemExit(96)
signal.signal(signal.SIGTERM,handler)
signal.signal(signal.SIGINT,handler)
for j in json.loads(os.environ['STAGES']):
    name,step,mem,profile=j
    outfile=P('logs')/(name+'.log')
    assert not outfile.exists() and profile in ('main','prior')
    while smi()<mem:
        event('waiting_for_memory',job=name)
        if time.time()+90>=end:raise SystemExit(93)
        time.sleep(60)
    if used()>38_000_000_000 or shutil.disk_usage(root).free<10_000_000_000 or time.time()+60>=end:
        event('budget_limit',job=name);raise SystemExit(91)
    env=dict(os.environ,STEP=step,PYTHONPATH=str(root/'src'),PATH=os.environ['PY_'+profile]+':'+os.environ['PATH'],
             EXPIRES=str(end-45),LAUNCH_ID=name)
    with open('src/'+step.split(':')[0]+'.py','rb') as src,outfile.open('xb') as log:
        command=['timeout','--signal=TERM','--kill-after=10',str(int(end-time.time()-15)),'python','-B','-u','-']
        proc=sp.Popen(command,env=env,stdin=src,stdout=log,stderr=sp.STDOUT,start_new_session=True)
        try:
            event('running',job=name,child=proc.pid)
            while proc.poll() is None:
                if time.time()>=end or used()>=38_000_000_000 or shutil.disk_usage(root).free<10_000_000_000:
                    stop(proc);event('budget_limit',job=name);raise SystemExit(92)
                try:proc.wait(timeout=8)
                except sp.TimeoutExpired:pass
        finally:stop(proc)
    event('passed' if proc.returncode==0 else 'failed',job=name,returncode=proc.returncode)
    if proc.returncode:raise SystemExit(1)
event('complete')
