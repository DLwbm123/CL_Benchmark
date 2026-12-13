"""Single-device entry point for a fresh protected run. All settings come from the environment."""
import os, sys, subprocess as sp, json, time, shutil
from pathlib import Path as P
root=P.cwd().resolve()
assert (root/'src').is_dir() and (root/'src'/'control.py').is_file()
os.environ['ROOT_PATH']=str(P(os.environ['ROOT_PATH']).resolve(strict=True))
assert not (root/'summary'/'history_input.json').exists(), 'Use a clean workspace with only the src directory copied in.'
for name in ('private','cache','logs','state','weights','summary','tmp'):
    dest=root/name
    dest.mkdir(exist_ok=True,mode=0o700)
    assert not dest.is_symlink() and dest.resolve().parent==root
os.umask(0o077)
assert shutil.disk_usage(root).free>12_000_000_000
env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':str(root/'src'),
    'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'1',
    'CUDA_DEVICE_ORDER':'PCI_BUS_ID','CUBLAS_WORKSPACE_CONFIG':':4096:8'}
env.update({k:str(root/'tmp') for k in ('TMPDIR','TMP','TEMP')})
env.update({k:str(root/'cache') for k in ('TORCH_HOME','XDG_CACHE_HOME','CUDA_CACHE_PATH','TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR')})
index=str(int(env['DEVICE_INDEX']))
uuid=sp.check_output(['nvidia-smi','-i',index,'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
assert uuid.startswith('GPU-') and uuid==env['DEVICE_UUID']
env['CUDA_VISIBLE_DEVICES']=uuid
for n in ('PY_main','PY_prior'):
    env[n]=env.get(n,str(P(sys.executable).parent))
    assert (P(env[n])/'python').exists()
env['END_BY']=str(int(time.time()+23*3600))
queues={
    '01':[['measure','speed',16500,'main']],
    '02':[['seen','clinical',8000,'prior']],
    '03':[['testengine','qualify',18000,'main']],
    '04':[['orders1','train:fresh',25700,'main']],
    '05':[['controlcases','diagnose:archive',15000,'main'],['testrepair','repair:probe',15000,'main']],
    '06':[['recover1','repair:full',17000,'main'],['readrecovery','diagnose:fixed',15000,'main']],
    '07':[['original1','train:default',25700,'main'],['ordereval1','evaluate',14700,'main']],
    '15':[['classread1','read_class:audit',13300,'main']],
    '16':[['classval1','class_reference',12000,'main']],
    '19':[['slicecheck1','class_cohort:batch1',11200,'main']],
    '17':[['cohort1','class_cohort',15300,'main']],
    '09':[['tail1','train:tail',21500,'main']],
    '08':[['rerender1','diagnose:replay',15500,'main']]}
cpu={'18':[('class_stats','split')],
     '10':[('inspect_archive','archive'),('log_checks','audit')],
     '11':[('resample','medical'),('audit_scores','medical')],
     '12':[('anomaly_stats','archive'),('verify_run','clinical')],
     '13':[('anomaly_stats','repaired'),('audit_scores','repaired')],
     '14':[('resample','ordering'),('audit_scores','ordering'),('verify_run','final')]}
key=os.environ['BLOCK']
if key in cpu:
    env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',PATH=env['PY_main']+os.pathsep+env['PATH'])
    for file,part in cpu[key]:
        env['SECTION']=part
        with (root/'src'/(file+'.py')).open('rb') as f:
            sp.run(['python','-B','-'],stdin=f,cwd=root,env=env,check=True,timeout=240)
elif key in queues:
    if key=='07':
        for suffix in ('04','06')+(('09',) if (root/'state/control_09.json').is_file() else ()):
            assert json.loads((root/'state'/('control_'+suffix+'.json')).read_text())['status']=='complete'
    env.update(QUEUE_ID=key,STAGES=json.dumps(queues[key]))
    with (root/'src/control.py').open('rb') as f:
        env['PATH']=env['PY_main']+os.pathsep+env['PATH']
        sp.run(['python','-B','-u','-'],cwd=root,stdin=f,env=env,check=True)
else:raise ValueError('Unknown block')
