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
 assert wd.resolve()==P(os.environ['ROOT_PATH'])/'experiments'/'20261220_02'
 def budget():
  if time.time()>deadline-60:raise TimeoutError('wall')
  if size()>=35000000000 or shutil.disk_usage(wd).free<8000000000:raise RuntimeError('disk')
 def probe():
  cmd=['nvidia-smi','-i',os.environ['DEVICE_UUID']]
  i,m,u=map(int,sp.check_output(cmd+['--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=12).split(','))
  assert i==4
  apps=sp.check_output(cmd+['--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=12).strip()
  return not apps and m<512 and u<=5,m,u,len(apps.splitlines())
 completed=[]
 for part in ['worker','regular','labels']:
  srcfile=P('src')/(part+'.py')
  done=P('state')/(part+'.done')
  if not srcfile.exists():
   if part=='worker':raise FileNotFoundError(srcfile)
   continue
  if not done.exists():
   ready=0
   while ready<3:
    budget()
    ok,used,u,n=probe()
    ready=ready+1 if ok else 0
    write('waiting',part=part,used=used,utilization=u,apps=n,consecutive=ready)
    if ready<3:time.sleep(15)
   budget()
   with srcfile.open('rb') as src,open('logs/'+part+'.log','ab',buffering=0) as out:
    proc=sp.Popen(['python','-B','-u','-'],stdin=src,stdout=out,stderr=sp.STDOUT,start_new_session=True)
    audit=set()
    while proc.poll() is None:
     budget()
     loc=P('/proc')/str(proc.pid)
     try:
      kids=(loc/'task'/str(proc.pid)/'children').read_text().split()
      ids=[str(proc.pid)]+kids
      ps=sp.run(['ps','-p',','.join(ids),'-o','pid=,ppid=,args='],text=True,capture_output=True).stdout.strip()
      for line in ps.splitlines():
       if line not in audit:
        if 'python -B -u -' in line or 'python -B -' in line:print('checked',line,flush=True)
        else:print('check unexpected child',line.split()[0],flush=True)
        audit.add(line)
      if 'gpu' not in audit:
       gpu=sp.check_output(['nvidia-smi','-i','4','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=12)
       hits=[row for row in gpu.splitlines() if row.split(',')[0] in ids]
       if hits:
        for row in hits:print('gpu4 pid, basename and memory',row.split(',')[0],P(row.split(',')[1].strip()).name,row.split(',')[-1],flush=True)
        audit.add('gpu')
     except FileNotFoundError:pass
     write('running',part=part,worker=proc.pid,checked_gpu='gpu' in audit)
     try:proc.wait(timeout=12)
     except sp.TimeoutExpired:pass
    if proc.returncode or not done.exists():raise RuntimeError(part+' exit '+str(proc.returncode))
  completed.append(part)
 write('complete',parts=completed)
except BaseException as exc:
 stop()
 write('stopped',reason=repr(exc))
 raise
