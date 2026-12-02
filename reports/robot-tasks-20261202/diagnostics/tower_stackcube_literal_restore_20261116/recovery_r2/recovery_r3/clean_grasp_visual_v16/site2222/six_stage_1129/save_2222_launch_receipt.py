import json,os
from pathlib import Path
base=Path('D:/codex_project/机器人')
out=base/'outputs/Tower_六阶段奖励_20261129/PPO数值修复'
rec=json.loads((base/'diagnostics/stack_deploy_20261031/watch_first_update2222_2222.json').read_bytes())
j=rec['data'];p=out/'2222启动核验.json';v=json.loads(p.read_bytes())
assert j['own_guard']['id']==v['cpu_ready']['id'] and j['own_guard']['gpu']==2
v.update(real_launch=dict(guard=j['own_guard'],site='2222',gpu=2),learner=dict(checked_at=rec['finished'],status=j['status'],steps=j['steps'],adam=j['adam'],ppo=j['native_fields']))
def save(path,obj):
    tmp=path.with_suffix('.launch.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),'utf8');os.replace(tmp,path)
save(p,v)
live=out/'训练进度.json';c=json.loads(live.read_bytes())
if c.get('site')!='2222' or c.get('status')=='queued' or ((c.get('steps') or 0)==0 and (j.get('steps') or 0)>0):
    save(live,dict(job=v['cpu_ready']['id'],site='2222',gpu=2,status=j['status'],steps=j['steps'] or 0,adam=j['adam'] or 0,guard=j['own_guard'],ppo_numerics=j['native_fields'],checked_at=rec['finished']))
print(json.dumps(v['learner']))
