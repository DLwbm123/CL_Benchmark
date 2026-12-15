"""Run from a dedicated work directory. A new invocation never resets the clock."""
import os,sys,time,json,subprocess as sp
from pathlib import Path as P
root=P.cwd().resolve()
os.umask(0o077)
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONPATH=str(root/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='1',CUDA_DEVICE_ORDER='PCI_BUS_ID',CUBLAS_WORKSPACE_CONFIG=':4096:8')
for k in ['TMPDIR','TMP','TEMP']:env[k]=str(root/'tmp')
for k in ['TORCH_HOME','XDG_CACHE_HOME','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','NUMBA_CACHE_DIR']:env[k]=str(root/'cache')
index=env['DEVICE_INDEX']
index0,uuid,mem=sp.check_output(['nvidia-smi','-i',index,'--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
assert index==index0 and uuid.startswith('GPU-') and int(mem)>14500
env['DEVICE_UUID']=env['CUDA_VISIBLE_DEVICES']=uuid
assert P(env['ROOT_PATH']).is_absolute() and P(env['ROOT_PATH']).exists()
run=env['RUN_NO']; assert run.isdigit()
file=P('state/start.json')
if file.exists():
    rec=json.loads(file.read_text())
    assert rec['uuid']==uuid
    remaining=int(rec['time']+22.75*3600-time.time())
else:remaining=22*3600+45*60
assert remaining>90
with open('logs/guard_'+run+'.log','xb')as out,open('src/guard.py','rb')as inp:
    sub=sp.Popen(['timeout','--signal=TERM','--kill-after=15s',str(remaining)+'s','python','-B','-u','-'],stdin=inp,env=env,stdout=out,stderr=sp.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=sub.pid,device=index,free_before=int(mem),remaining=remaining)))
