"""Select three devices with the largest memory headroom from the permitted pool."""
import os,sys,json,time,subprocess as sp
from pathlib import Path as P
def launch(env):
 os.umask(0o077)
 assert not P('state/active.json').exists()
 rows=sp.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 pool={int(x)for x in env['POOL'].split(',')}
 cards=sorted([(int(f),int(g),u,int(b))for g,u,f,b in [v.split(', ')for v in rows.splitlines()] if int(g)in pool],reverse=True)
 print('id,free MiB,util',[(g,f,b)for f,g,u,b in cards])
 assert len(cards)>=3 and cards[2][0]>=13000
 chosen=[(k,g,u)for k,(f,g,u,b)in zip(['5','04','12'],cards)]
 start=time.time();hard=json.loads(P('state/plan.json').read_text())['budget']['wall_seconds']
 P('state/active.json').write_text(json.dumps(dict(attempt=1,start=start,deadline=start+hard,cards=chosen)))
 with open('src/control.py','rb')as f,open('logs/ctrl.log','ab')as o:
  q=sp.Popen(['timeout','-k','10s',str(hard-1)+'s','python','-B','-u','-'],env=env,stdin=f,stdout=o,stderr=sp.STDOUT,start_new_session=True)
 print('controller',sp.check_output(['ps','-p',str(q.pid),'-ww','-o','pid=,args='],text=True).strip())
 for _ in range(25):
  if P('state/pids_1.json').is_file() or q.poll()!=None:break
  time.sleep(.16)
 print(P('logs/ctrl.log').read_text()[-510:])
if __name__=='__main__':launch(dict(os.environ))
