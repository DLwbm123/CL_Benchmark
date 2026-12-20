import os, sys, time, json, subprocess as sp, shutil, signal, fcntl, resource
from pathlib import Path as P
os.umask(0o077)
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_FSIZE,(768*1024**2,768*1024**2))
wd=P.cwd()
lock=open('state/lock','a')
fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
started=float(P('state/start').read_text())
deadline=started+85200
def size():
 t=0
 for f in wd.rglob('*'):
  try:t+=f.lstat().st_blocks*512
  except FileNotFoundError:pass
 return t
def write(status,**more):
 tmp=P('state/control.tmp')
 tmp.write_text(json.dumps(dict(status=status,pid=os.getpid(),start=started,deadline=deadline,time=time.time(),device=4,bytes=size(),**more))+'\n')
 tmp.replace('state/control.json')
def handle(*args):raise InterruptedError('controller signal')
for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,handle)
def stop():
 if proc is not None and proc.poll() is None:
  os.killpg(proc.pid,signal.SIGTERM)
  try:proc.wait(15)
  except sp.TimeoutExpired:
   os.killpg(proc.pid,signal.SIGKILL)
   proc.wait()
proc=None
try:
 assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
 assert wd.resolve()==P(os.environ['ROOT_PATH'])/'experiments'/'20261219_01'
 def budget():
  if time.time()>deadline-60:raise TimeoutError('wall')
  if size()>=35000000000 or shutil.disk_usage(wd).free<8000000000:raise RuntimeError('disk')
 while True:
  budget()
  q=sp.check_output(['nvidia-smi','-i',os.environ['DEVICE_UUID'],'--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True,timeout=15)
  i,m=map(int,q.split(','))
  assert i==4
  if m>=30720:break
  write('waiting',free_mib=m);time.sleep(40)
 with open('src/worker.py','rb') as src,open('logs/run.log','ab',buffering=0) as out:
  proc=sp.Popen(['python','-B','-u','-'],stdin=src,stdout=out,stderr=sp.STDOUT,start_new_session=True)
  while proc.poll() is None:
   budget()
   write('running',worker=proc.pid)
   try:proc.wait(timeout=10)
   except sp.TimeoutExpired:pass
  if proc.returncode or not P('state/complete.json').exists():raise RuntimeError('exit '+str(proc.returncode))
  write('complete',worker=proc.pid)
except BaseException as exc:
 stop()
 write('stopped',reason=repr(exc))
 raise
