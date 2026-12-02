"""Local progress reader for this one experiment. Exits when both queue rows end."""
from pathlib import Path
import json
import subprocess
import sys
import time
root=Path(r'D:\codex_project\机器人\tmp\pick_home_reward_trial_20261201')
data=Path(r'D:\codex_project\机器人\diagnostics\pick_home_reward_trial_20261201')
end={'completed','failed','stopped','cancelled','canceled','held','blocked'}
# Queue handles execution. This process only reads the two job rows.
def get(name):
    p=root/(name+'.py')
    run=subprocess.run([sys.executable,'-B',str(root/'transport.py'),str(p)],capture_output=True,text=True)
    result=json.loads((data/(name+'_7009.json')).read_bytes())
    if run.returncode or result.get('rc') or not isinstance(result.get('data'),dict):
        raise RuntimeError(result.get('stderr','')[-240:])
    return result['data']
last=None
for _ in range(115):
    try:
        b=get('status_trial')
        h=get('status_holdout') if b.get('status') in end and (root/'status_holdout.py').exists() else {}
        e=b.get('eval',[]);latest=e[-1] if e else {}
        k=(b.get('status'),len(e),b.get('updates',{}).get('rounds',0)//5,h.get('status'),h.get('completed_roles'))
        if k!=last:
            print(json.dumps({'train':k[0],'rounds':b.get('updates',{}).get('rounds',0),'updates':b.get('updates',{}).get('actual',0),'eval':latest,'physics':b.get('instrumentation',{}).get('rows',0),'holdout':h.get('status'),'roles':h.get('completed_roles'),'reason':b.get('reason') or h.get('reason')}),flush=True)
            last=k
        if b.get('status') in end and (b.get('status')!='completed' or h.get('status') in end):
            break
    except (OSError,ValueError,RuntimeError) as err:
        print('READ_RETRY',str(err)[:200],flush=True)
    time.sleep(60)

