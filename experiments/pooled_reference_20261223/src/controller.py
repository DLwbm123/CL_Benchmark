"""Bounded, single-device dispatcher for the five independent random initializations."""
import os,sys,time,json,subprocess as sp,signal,shutil,resource,fcntl
from pathlib import Path as P
os.umask(0o077)
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_FSIZE,(768*1024**2,768*1024**2))
wd=P.cwd()
assert wd.resolve()==P(os.environ['ROOT_PATH'])/'experiments'/'20261223_01'
assert os.environ['CUDA_VISIBLE_DEVICES']==os.environ['DEVICE_UUID'] and int(os.environ['DEVICE_INDEX'])==4
lock=open('state/lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
started=float(P('state/start').read_text())
deadline=started+84600
jobs={};seen=set();gpu=set()
def size():
    n=0
    for p in wd.rglob('*'):
        try:n+=p.lstat().st_blocks*512
        except FileNotFoundError:pass
    return n
def write(mode,**kwargs):
    now=time.time()
    out=dict(status=mode,start=started,time=now,deadline=deadline,bytes=size(),device=4,pid=os.getpid(),
             workers={tag:q.pid for tag,q in jobs.items()},**kwargs)
    tmp=P('state/control.part')
    tmp.write_text(json.dumps(out));tmp.replace('state/control.json')
def handle(*args):raise InterruptedError('stopped')
for sig in [signal.SIGINT,signal.SIGTERM]:signal.signal(sig,handle)
def budget():
    if time.time()>deadline-100:raise TimeoutError('deadline')
    if size()>=20000000000 or shutil.disk_usage(wd).free<8000000000:raise RuntimeError('disk')
def available():
    device,free=map(int,sp.check_output(['nvidia-smi','-i',os.environ['DEVICE_UUID'],'--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True,timeout=10).strip().split(','))
    assert device==4
    return free
def submit(tag):
    budget()
    script='train' if tag.isdecimal() else tag
    env=dict(os.environ,DRAW_ID=tag)
    with open('src/'+script+'.py','rb') as inp,open('logs/'+tag+'.log','ab',buffering=0) as log:
        worker=sp.Popen(['python','-B','-u','-'],stdin=inp,stdout=log,stderr=sp.STDOUT,start_new_session=True,env=env)
    jobs[tag]=worker
    print('start',tag,worker.pid,flush=True)
def inspect():
    for q in jobs.values():
        if q.poll() is not None:continue
        try:
            ids=[str(q.pid)]+(P('/proc')/str(q.pid)/'task'/str(q.pid)/'children').read_text().split()
            lines=sp.run(['ps','-p',','.join(ids),'-o','pid=,ppid=,args='],capture_output=True,text=True).stdout.splitlines()
            for s in lines:
                if s in seen:continue
                if s.endswith('python -B -u -') or s.endswith('python -B -'):print('checked',s.strip(),flush=True);seen.add(s)
                elif q.pid==int(s.split()[0]) and q.poll() is None and '<defunct>' not in s:raise RuntimeError('unexpected entry point')
            if q.pid not in gpu:
                for s in sp.check_output(['nvidia-smi','-i','4','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True,timeout=10).splitlines():
                    if s.split(',')[0] in ids:
                        print('GPU4',s.split(',')[0],P(s.split(',')[1].strip()).name,s.split(',')[-1],flush=True)
                        gpu.add(q.pid)
        except FileNotFoundError:pass
def mark(tag):
    return P('state')/('fit_'+tag+'.json' if tag.isdecimal() else ('checks' if tag=='qualify' else 'evaluation')+'.done')
def phase(tags,limit):
    queue=[v for v in tags if not mark(v).is_file()]
    while queue or jobs:
        budget()
        for t,q in list(jobs.items()):
            if q.poll() is None:continue
            if q.returncode or not mark(t).is_file():raise RuntimeError(t+' exit '+str(q.returncode))
            del jobs[t]
            print('finished',t,flush=True)
        free=None
        if queue and len(jobs)<limit:
            free=available()
            if free>=18500:submit(queue.pop(0))
        inspect()
        if queue or jobs:
            write('running' if jobs else 'waiting',pending=queue,free=free)
            time.sleep(3 if any(q.pid not in gpu for q in jobs.values()) else 9)
try:
    phase(['qualify'],1)
    phase([str(i) for i in range(1,6)],2)
    phase(['evaluation'],1)
    assert all(mark(t).exists() for t in ['qualify','1','2','3','4','5','evaluation'])
    write('complete')
except BaseException as exc:
    for q in jobs.values():
        if q.poll() is None:
            try:os.killpg(q.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:q.wait(15)
            except sp.TimeoutExpired:os.killpg(q.pid,signal.SIGKILL);q.wait()
    write('stopped',reason=repr(exc))
    raise
