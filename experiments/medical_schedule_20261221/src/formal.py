"""Parallel independent training streams on the same physical card if both fit, otherwise one at a time."""
import os,sys,json,subprocess as sp,time
from pathlib import Path as P
def free():
    i,m=map(int,sp.check_output(['nvidia-smi','-i',os.environ['DEVICE_UUID'],'--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True,timeout=12).split(','))
    assert i==7
    return m
def check(pid):
    row=sp.run(['ps','-p',str(pid),'-o','pid=,ppid=,args='],text=True,capture_output=True).stdout.strip()
    assert row.endswith('python -B -u -'),(pid,'process entry')
    print('worker',row,flush=True)
def run():
    assert P('state/screen.done').is_file()
    locked=json.loads(P('state/locked.json').read_text())
    assert locked['finalized'] and set(locked['selected'])=={'ted','cauaug'}
    fp=P('state/lanes.json')
    if not fp.exists():
        room=free()
        fp.write_text(json.dumps(dict(slots=3 if room>=61000 else 2,free_mib=room)))
    count=json.loads(fp.read_text())['slots']
    print('streams',count,flush=True)
    running={};queue=[i for i in range(count) if not P('state/stream%d.done'%i).is_file()]
    seen=set()
    try:
        while queue or running:
            if queue:
                room=free()
                if room>=21000+19000*len(running):
                    j=queue.pop(0)
                    with open('src/sequence.py','rb') as file,open('logs/stream%d.log'%j,'ab',buffering=0) as log:
                        job=sp.Popen(['python','-B','-u','-'],env=dict(os.environ,STREAM_NO=str(j),STREAM_COUNT=str(count)),stdin=file,stdout=log,stderr=sp.STDOUT)
                    running[j]=job
                    check(job.pid)
            for j,p in list(running.items()):
                if p.poll() is not None:
                    assert p.returncode==0 and P('state/stream%d.done'%j).is_file(),(j,p.returncode)
                    print('finished',j,flush=True)
                    del running[j]
            if running:
                for row in sp.check_output(['nvidia-smi','-i','7','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=12).splitlines():
                    if row.count(',')!=2:continue
                    pid,exe,mem=[x.strip() for x in row.split(',')]
                    if pid in {str(p.pid) for p in running.values()} and pid not in seen:
                        print('GPU7',pid,P(exe).name,mem,flush=True)
                        seen.add(pid)
            if queue or running:time.sleep(10)
        results=[json.loads(P('state/stream%d.done'%j).read_text()) for j in range(count)]
        assert sum(v['trained'] for v in results)==10 and sum(v['references'] for v in results)==25
        P('state/formal.done').write_text(json.dumps(dict(time=time.time(),trained=10,references=25)))
    finally:
        for job in running.values():
            if job.poll() is None:
                job.terminate()
                try:job.wait(15)
                except sp.TimeoutExpired:job.kill();job.wait()
if __name__=='__main__':run()
