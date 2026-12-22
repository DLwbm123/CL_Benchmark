"""Run the fixed training and evaluation stages after the development stage releases its lock."""
from pathlib import Path as P
import os,fcntl,time,json
import audit
import decision

def handoff():
    assert P.cwd().name=='20261222_01'
    deadline=float(P('state/start').read_text())+84600
    assert json.loads(os.environ['BATCH_UNITS'])==['decision','finalfit','evaluation']
    with open('state/lock','a') as fp:
        print('queued',os.getpid(),'remaining_s',round(deadline-time.time()),flush=True)
        fcntl.flock(fp,fcntl.LOCK_EX)
        info=json.loads(P('state/control.json').read_text())
        assert info['status']=='complete' and info['parts']==['confirm']
        assert P('state/confirm.done').exists() and not P('state/locked.json').exists()
        assert time.time()<deadline-120
        audit_info=audit.development()
        assert audit_info['valid_development']==17
        observed={k:decision.summarize(k)['winner'] for k in ('ted','cauaug')}
        print('validated',audit_info['valid_development'],'selected',observed,flush=True)
        if not all(observed.values()):raise RuntimeError('review incomplete selection')
    controller=P('src/controller.py')
    exec(compile(controller.read_text(),str(controller),'exec'),{'__name__':'__main__'})
if __name__=='__main__':handoff()
