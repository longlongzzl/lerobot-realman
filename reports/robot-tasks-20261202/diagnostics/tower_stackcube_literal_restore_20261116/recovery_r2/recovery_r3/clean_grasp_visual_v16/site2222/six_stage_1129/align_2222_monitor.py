import ast,base64,json,os,zlib
from pathlib import Path
h=Path(__file__).resolve().parent
p=h/'preserve_ppo2222.py'
t=p.read_text('utf8')
b=next(n.value for n in ast.walk(ast.parse(t)) if isinstance(n,ast.Constant) and isinstance(n.value,bytes))
u=zlib.decompress(base64.b64decode(b)).decode()
u=u.replace("work=base/'ours_tower_","work=base/'codex_tower_")
compile(u,'preserve','exec')
p.write_text(t.replace(repr(b),repr(base64.b64encode(zlib.compress(u.encode())))),'utf8')
q=h/'prepare_ppo2222.py';v=q.read_text('utf8')
v=v.replace("['/myhome/lpy/claude_gpu_leases/gpu%d_queue_%s'", "['/data4/py/claude_gpu_leases/gpu%d_queue_%s'")
v=v.replace("save(op+'_ppo2222',t,True)",'''if op=='preserve':t=t.replace("work=base/'ours_tower_","work=base/'codex_tower_")
    save(op+'_ppo2222',t,True)''')
compile(v,'prepare','exec');q.write_text(v,'utf8')
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/PPO数值修复')
proof=json.loads(Path('D:/codex_project/机器人/diagnostics/stack_deploy_20261031/ready_ppo2222_2222.json').read_bytes())
row=json.loads(Path('D:/codex_project/机器人/diagnostics/stack_deploy_20261031/queue_ppo2222_2222.json').read_bytes())
other=json.loads((h/'standby_7001.result.json').read_bytes())
assert proof['data']['ready'] and row['data']['result']=='queued' and other['data']['status']=='held'
(out/'2222启动核验.json').write_text(json.dumps(dict(cpu_ready=proof['data'],queue=row['data'],registered_at=row['finished'],prior_ticket=other['data']),ensure_ascii=False,indent=2),'utf8')
live=out/'训练进度.json'
if json.loads(live.read_bytes()).get('site')=='7001':
    temp=out/'候选迁移.tmp'
    temp.write_text(json.dumps(dict(site='2222',job=row['data']['id'],status='queued',preferred_gpu=2,registered_at=row['finished'],steps=0,adam=0),ensure_ascii=False,indent=2),'utf8')
    os.replace(temp,live)
