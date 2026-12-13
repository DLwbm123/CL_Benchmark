"""Regenerate tables, rankings, figures and the Chinese report from aggregate numbers."""
from pathlib import Path
import os, sys, subprocess
assert Path('src').is_dir() and Path('summary/history_input.json').exists(), 'Run from the bundle root'
for task in ['history','stability','tables','figures','report']:
    env={**os.environ,'PYTHONPATH':str(Path('src').resolve()),'CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'}
    for k in ('MATRIX_FILE','METRIC_CODE','EXPORT_AGGREGATES'):
        env.pop(k,None)
    with Path('src',task+'.py').open('rb') as p:
        env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env['PATH']
        subprocess.run([Path(sys.executable).name,'-B','-'],stdin=p,env=env,check=True)
