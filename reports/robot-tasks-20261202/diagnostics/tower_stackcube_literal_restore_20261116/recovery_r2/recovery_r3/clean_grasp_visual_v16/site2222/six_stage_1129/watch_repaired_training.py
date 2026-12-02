from pathlib import Path
import base64,zlib,ast,json,os
h=Path(__file__).resolve().parent
old='ours_tower_open_plateau_s1_7001_20261130_r1';new='ours_tower_open_plateau_ppo_s1_7001_20261130_r2'
for prefix in ('read','preserve','verify'):
    p=h/(prefix+'_open7001.py')
    s=p.read_text('utf8')
    data=next(x.value for x in ast.walk(ast.parse(s)) if isinstance(x,ast.Constant) and isinstance(x.value,bytes))
    body=zlib.decompress(base64.b64decode(data)).decode().replace(old,new).replace('diag_tower_open_plateau_checkpoints_7001','diag_tower_ppo_numeric_checkpoints_7001')
    if prefix=='read':
        body=body.replace('print(json.dumps(out))',"""stat=latest(native/'original_stack_stats.jsonl')
out['ppo_numerics']={k:stat.get(k) for k in ('iteration','terminated_count','timeout_only_count','rollout_value_absmax','return_absmax','final_bootstrap_absmax','grad_actor','grad_critic','actor_clip_coef_mean','critic_clip_coef_mean')}
print(json.dumps(out))""")
    (h/(prefix+'_ppo7001.py')).write_text(s.replace(repr(data),repr(base64.b64encode(zlib.compress(body.encode())))),'utf8')
s=(h/'watch_open7001.py').read_text('utf8').replace('_open7001','_ppo7001').replace('/足够张爪对照','/PPO数值修复')
(h/'watch_ppo7001.py').write_text(s,'utf8')
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/足够张爪对照/训练进度.json')
tmp=out.with_suffix('.pending')
tmp.write_text(json.dumps(dict(status='replaced_before_submission',site='7001',steps=0,adam=0,successor=new),indent=2),'utf8')
os.replace(tmp,out)

