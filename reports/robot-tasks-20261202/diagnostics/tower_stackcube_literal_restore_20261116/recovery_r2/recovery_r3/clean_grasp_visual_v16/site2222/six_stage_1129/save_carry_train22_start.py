from pathlib import Path
import os,json
src=Path('D:/codex_project/机器人/diagnostics/stack_deploy_20261031')
out=Path('D:/codex_project/机器人/outputs/Tower_六阶段奖励_20261129/闭爪与搬运同一指腹目标')
def read(name):return json.loads((src/(name+'_22.json')).read_bytes())
job='ours_tower_carry_pad_target_s1_22_20261201_r1'
stage=read('carry_launch_pins22')['data']
queue=read('queue_carry_train22')['data']
state=read('read_carry_train22')
j=state['data']
assert j['job']==job==queue['id']==stage['id']==j['guard']['id']
assert stage['six_stage']['off_center_compensation'] and stage['six_stage']['wrist_turn'] and stage['ppo_numerics']['passed']
assert stage['initial']['model_step']==0 and stage['initial']['optimizer_states']==0 and stage['initial']['parent_checkpoint'] is None
assert j['native_reward']['passed'] and j['native_reward']['version']=='tower_six_stage_carry_pad_target_v4'
assert j['status']=='running' and j['steps']>0 and j['adam']>0 and j['home'] and j['phase_exposure'].get('iteration',0)>=3
receipt=dict(job=job,server='22',gpu=j['gpu'],priority=queue['priority'],checked_at=state['finished'],target_steps=29995008,guard=j['guard'],initialization=stage['initial'],reward=j['native_reward'],home=j['home'],model_steps=j['steps'],optimizer_updates=j['adam'],ppo=j.get('ppo',{}),first_exposure=j['phase_exposure'],formal_evaluations=j['eval_count'])
f=out/'从零长训启动核验.json';tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(receipt,ensure_ascii=False,indent=2),'utf8');os.replace(tmp,f)
print(json.dumps({k:receipt[k] for k in ['server','gpu','target_steps','model_steps','optimizer_updates','first_exposure','formal_evaluations']}))

