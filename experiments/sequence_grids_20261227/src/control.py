from pathlib import Path as P
import sys,os,time,signal,json,subprocess as sp,resource
sys.path.insert(0,str(P.cwd()/'src'))
from support import *
os.umask(0o077)
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_FSIZE,(268435456,268435456))
job=rd('state/active.json'); plan=rd('state/plan.json');stamp=job['attempt']
def size():
 return sum(p.stat().st_blocks*512 for p in run.rglob('*') if p.exists() and not p.is_symlink())
def log(**kw):
 print(json.dumps(dict(sec=round(time.time()-job['start'],1),**kw)),flush=True)
def guard():
 u=size()
 assert u<plan['budget']['guard_bytes'] and time.time()<job['deadline']-30,(u,time.time())
 return u
def stop(*args):raise SystemExit(1)
signal.signal(signal.SIGTERM,stop)
ps={}
try:
 log(initial=guard())
 for lane,gid,uuid in job['cards']:
  env=dict(os.environ,LANE=lane,DEVICE_UUID=uuid,DEVICE_INDEX=str(gid),CUDA_VISIBLE_DEVICES=uuid)
  with open('src/infer.py','rb') as f,open(f'logs/{stamp}_{gid}.log','ab') as out:
   q=sp.Popen(['python','-B','-u','-'],env=env,stdin=f,stdout=out,stderr=sp.STDOUT)
  ps[gid]=q
  log(launched=q.pid,device=gid)
 save(f'state/pids_{stamp}.json',{gid:q.pid for gid,q in ps.items()})
 status=sp.check_output(['ps','-ww','-p',','.join(map(str,[os.getpid()]+[q.pid for q in ps.values()])),'-o','pid=,ppid=,args='],text=True)
 assert all(s.strip().endswith('python -B -u -')for s in status.splitlines()),status
 log(names=status)
 last=0
 while any(q.poll() is None for q in ps.values()):
  u=guard()
  if time.time()-last>45:log(usage=u,workers=[q.poll()for q in ps.values()]);last=time.time()
  time.sleep(3)
 state=dict(rc={gid:q.returncode for gid,q in ps.items()},finish=time.time(),usage=size())
 save(f'state/exit_{stamp}.json',state)
 log(**state)
finally:
 for q in ps.values():
  if q.poll() is None:q.terminate()
 for q in ps.values():
  try:q.wait(timeout=6)
  except sp.TimeoutExpired:q.kill();q.wait()
