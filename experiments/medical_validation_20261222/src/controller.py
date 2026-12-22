"""Private bounded GPU runner. No credentials, task names or paths in argv."""
import os,sys,time,json,subprocess as sp,signal,shutil,resource,fcntl
from pathlib import Path as P
os.umask(0o077)
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_FSIZE,(768*1024**2,768*1024**2))
wd=P.cwd()
assert wd.resolve()==P(os.environ['ROOT_PATH'])/'experiments'/'20261222_01'
assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID']
assert int(os.environ['DEVICE_INDEX'])==7
lock=open('state/lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
started=float(P('state/start').read_text())
deadline=started+84600
plan=json.loads(os.environ['BATCH_UNITS'])
assert plan and all(t.isalnum() or t.replace('_','').isalnum() for t in plan)
def size():
 total=0
 for f in wd.rglob('*'):
  try:total+=f.lstat().st_blocks*512
  except FileNotFoundError: pass
 return total
def prior_size():
 total=0
 for p in (wd.parent/'20261221_03').rglob('*'):
  try:total+=p.lstat().st_blocks*512
  except FileNotFoundError:pass
 return total
def write(status,**more):
 temp=P('state/control.tmp')
 temp.write_text(json.dumps(dict(status=status,pid=os.getpid(),start=started,deadline=deadline,time=time.time(),device=7,bytes=size(),**more))+'\n')
 temp.replace('state/control.json')
def handle(*args):raise InterruptedError('controller signal')
for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,handle)
def budget():
 if time.time()>deadline-90:raise TimeoutError('time')
 if size()+prior_size()>=25000000000 or shutil.disk_usage(wd).free<8000000000:raise RuntimeError('disk')
def probe():
 i,m=map(int,sp.check_output(['nvidia-smi','-i',os.environ['DEVICE_UUID'],'--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True,timeout=12).split(','))
 assert i==7
 return m
def stop():
 for p in jobs.values():
  if p.poll() is None:
   os.killpg(p.pid,signal.SIGTERM)
   try:p.wait(15)
   except sp.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
jobs={};done=[];seen=set();checked=set()
try:
 for stage in plan:
  budget()
  if P('state',stage+'.done').exists(): done.append(stage);continue
  needed=int(os.environ.get('MIN_FREE','18500'))
  free=probe()
  while free<needed:
   write('waiting',part=stage,free=free,required=needed)
   time.sleep(20);budget();free=probe()
  with open('src/'+stage+'.py','rb') as src,open('logs/'+stage+'.log','ab',buffering=0) as out:
   job=sp.Popen(['python','-B','-u','-'],stdin=src,stdout=out,stderr=sp.STDOUT,start_new_session=True)
  jobs[stage]=job
  while job.poll() is None:
   budget()
   try:
    ids=[str(job.pid)]+(P('/proc')/str(job.pid)/'task'/str(job.pid)/'children').read_text().split()
    ps=sp.run(['ps','-p',','.join(ids),'-o','pid=,ppid=,args='],text=True,capture_output=True).stdout.strip()
    for row in ps.splitlines():
     if row in seen:continue
     if row.endswith('python -B -u -') or row.endswith('python -B -'):print('checked',row,flush=True)
     else:print('check child',row.split()[0],flush=True)
     seen.add(row)
    if job.pid not in checked:
     gpu=sp.check_output(['nvidia-smi','-i','7','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=12)
     for row in gpu.splitlines():
      if row.split(',')[0] in ids:
       print('GPU7',row.split(',')[0],P(row.split(',')[1].strip()).name,row.split(',')[-1],flush=True)
       checked.add(job.pid)
   except FileNotFoundError:pass
   write('running',part=stage,worker=job.pid,checked_gpu=job.pid in checked)
   try:job.wait(timeout=10 if job.pid in checked else 3)
   except sp.TimeoutExpired:pass
  if job.returncode or not P('state',stage+'.done').exists():raise RuntimeError(stage+' exit '+str(job.returncode))
  done.append(stage)
 write('complete',parts=done)
except BaseException as exc:
 stop();write('stopped',reason=repr(exc),parts=done);raise
